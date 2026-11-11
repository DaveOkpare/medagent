"""Give a hyperosmolar hyperglycaemic state the fluid it is dying without.

Fifty-four visits code a hyperosmolar hyperglycaemic state, and **fifty-three order a single litre
of 0.9% sodium chloride across the whole twenty-four hours** -- twenty-three of them written as
"every 24 hours" in as many words. At the weights beside them that is nine to eleven millilitres
per kilogram. A hyperosmolar state carries a water deficit of a hundred millilitres per kilogram
and upwards, so these patients are offered about a tenth of what they have lost, and the condition
kills ten to twenty per cent of the people who have it, mostly through exactly that.

The notes are the side that is right. Fifty-one of the fifty-three discuss the rehydration and
they prescribe it properly: "1 L 0.9% normal saline bolus administered, followed by 250 mL/h",
"1000 mL bolus over 30 min, then continue", "2 L of 0.9% sodium chloride given over four hours".
Exactly one note agrees with the order it sits beside. So the record settles the target and only
the structured order was ever out of step, which is the shape the cholera and the burn classes
had too.

What is written is therefore the record's own regimen rather than a figure of mine: a litre as the
initial bolus, then 250 mL an hour with reassessment. That is seven litres across a day, the lower
end of the standard's half-to-one litre an hour (JBDS/NHS Scotland; Queensland Health), and it is
what these notes already say out loud.

What this does not do is vary the regimen by age or by heart failure. The guidelines flag caution
in heart failure, in advanced kidney disease and under fifty kilograms, but the caution is about
watching the response, not about a different prescription, and a slower rate is a bedside judgement
this pass has no standing to make. The one visit already above forty millilitres per kilogram is
left alone.

Usage:
    python src/sampling/let_a_hyperosmolar_state_be_rehydrated.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

A_HYPEROSMOLAR_STATE = ("hyperosmolar", "hhs")
A_SALINE = ("saline", "sodium chloride", "ringer", "hartmann")
AS_A_VOLUME_IS_WRITTEN = "mL"
# How many doses of each schedule reach the patient in a day, for reading what is ordered now.
A_DAY_HOLDS = {"every 24 hours": 1.0, "once daily": 1.0, "every 12 hours": 2.0,
               "every 8 hours": 3.0, "every 6 hours": 4.0, "every 4 hours": 6.0,
               "every 2 hours": 12.0, "every hour": 24.0}
A_SINGLE_RUN = 1.0
# A hyperosmolar state already at this much per kilogram has been prescribed for, whatever the
# schedule; only one visit of the fifty-four is, and it keeps what it has.
ENOUGH_PER_KILOGRAM = 40.0
THE_FIRST_HOUR = {"drug_name": "sodium chloride 0.9%", "dosage": 1000.0,
                  "dosage_unit": AS_A_VOLUME_IS_WRITTEN, "route": "intravenous",
                  "frequency": "once only",
                  "duration": "as an initial bolus over the first hour",
                  "adherence_status_verified": True}
THE_HOURS_AFTER = {"drug_name": "sodium chloride 0.9%", "dosage": 250.0,
                   "dosage_unit": AS_A_VOLUME_IS_WRITTEN, "route": "intravenous",
                   "frequency": "every hour",
                   "duration": "continued hourly with reassessment",
                   "adherence_status_verified": True}
THE_HIGHLIGHTS = ("sodium chloride 0.9% 1000 mL once only",
                  "sodium chloride 0.9% 250 mL every hour")
# What the old order said, wherever a note quotes it back.
# The gap classes allow a full stop, because "0.9%" carries one and a class excluding it cannot
# reach past the drug's own strength to the volume beside it.
AS_THE_OLD_ORDER_READS = re.compile(
    r"(?:0\.9\s*%\s*)?(?:normal\s+)?(?:sodium chloride|saline|NaCl)[^;\n]{0,30}?1000\s*m[Ll]"
    r"[^;\n]{0,30}?(?:every\s*24\s*hours|q24h|once daily|over (?:the first )?24\s*h)", re.I)
AS_THE_NEW_ORDER_READS = ("sodium chloride 0.9% 1000 mL as an initial bolus, then 250 mL hourly "
                          "with reassessment")


def it_is_a_hyperosmolar_state(encounter: Dict[str, Any]) -> bool:
    """Whether a visit codes a hyperosmolar hyperglycaemic state.

    Args:
        encounter: The visit.

    Returns:
        Whether it does.
    """
    named = " | ".join(str(one.get("name"))
                       for one in encounter["metadata"].get("diagnoses") or ()).lower()
    return any(word in named for word in A_HYPEROSMOLAR_STATE)


def the_saline_orders(encounter: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every intravenous crystalloid a visit orders by volume.

    Args:
        encounter: The visit.

    Returns:
        Those orders.
    """
    return [one for one in encounter.get("medications") or ()
            if any(word in str(one.get("drug_name", "")).lower() for word in A_SALINE)
            and str(one.get("dosage_unit")) == AS_A_VOLUME_IS_WRITTEN]


def the_volume_ordered(encounter: Dict[str, Any]) -> float:
    """How much crystalloid a visit's orders deliver in a day.

    Args:
        encounter: The visit.

    Returns:
        That volume in millilitres.
    """
    return sum((one.get("dosage") or 0.0)
               * A_DAY_HOLDS.get(str(one.get("frequency")), A_SINGLE_RUN)
               for one in the_saline_orders(encounter))


def it_is_already_prescribed_for(encounter: Dict[str, Any], weight_kg: Any) -> bool:
    """Whether a visit already orders enough fluid per kilogram to be a prescription.

    Args:
        encounter: The visit.
        weight_kg: The patient's weight.

    Returns:
        Whether it does, in which case it is left as it stands.
    """
    if not isinstance(weight_kg, (int, float)) or not weight_kg:
        return True
    return the_volume_ordered(encounter) / weight_kg >= ENOUGH_PER_KILOGRAM


def the_rehydration_set(encounter: Dict[str, Any]) -> int:
    """Write the two phases the standard prescribes in place of the standing order, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many orders were written.
    """
    orders = encounter.setdefault("medications", [])
    kept = [one for one in orders if one not in the_saline_orders(encounter)]
    written = [dict(THE_FIRST_HOUR), dict(THE_HOURS_AFTER)]
    wanted = kept + written
    if orders == wanted:
        return 0
    orders[:] = wanted
    return len(written)


def the_prose_restated(encounter: Dict[str, Any]) -> int:
    """Reword every sentence quoting the order that has been replaced, in place.

    Args:
        encounter: The visit, whose note is corrected in place.

    Returns:
        How many passages were reworded.
    """
    note = (encounter.get("note") or {}).get("note") or {}
    moved = 0
    for field, value in tuple(note.items()):
        if not isinstance(value, str):
            continue
        written, took = AS_THE_OLD_ORDER_READS.subn(AS_THE_NEW_ORDER_READS, value)
        if took:
            note[field] = written
            moved += took
    return moved


def the_highlights_rebuilt(patient: Dict[str, Any], encounter: Dict[str, Any]) -> bool:
    """Read a visit's crystalloid orders back into its timeline highlights, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounter: The visit, read but not changed.

    Returns:
        Whether the highlights moved.
    """
    index = encounter["metadata"].get("event_index")
    for entry in patient.get("expected_event_timeline") or ():
        if entry.get("event_index") != index:
            continue
        said = entry.setdefault("key_highlights", {}).setdefault("medication_highlights", [])
        kept = [one for one in said
                if not any(word in one.lower() for word in A_SALINE)]
        wanted = kept + list(THE_HIGHLIGHTS)
        if said == wanted:
            return False
        entry["key_highlights"]["medication_highlights"] = wanted
        return True
    return False


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Rehydrate one patient's hyperosmolar states by the standard, in place.

    Args:
        patient: The patient, whose timeline follows the orders.
        encounters: Their visits, corrected in place.

    Returns:
        How many of each repair was made.
    """
    counted: Dict[str, int] = {}

    def count(name: str, by: int) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    for encounter in encounters:
        if not it_is_a_hyperosmolar_state(encounter):
            continue
        weight = (encounter.get("vitals") or {}).get("weight_kg")
        if it_is_already_prescribed_for(encounter, weight):
            count("a hyperosmolar state already prescribed for, left alone", 1)
            continue
        count("an order written to the standard the notes discuss",
              the_rehydration_set(encounter))
        count("a passage restating the order", the_prose_restated(encounter))
        count("a timeline highlight reading the orders back",
              int(the_highlights_rebuilt(patient, encounter)))
    return counted


# A counter named this way reports a record the pass deliberately left alone, which is a census and
# not a repair. The two are split in the printed report so that "nothing to repair" reads as an
# empty dict rather than as a tally nobody can tell from unfinished work.
IT_WAS_LEFT_ALONE = ", left alone"


def as_the_report_reads(counted: Dict[str, int]) -> Dict[str, Dict[str, int]]:
    """One cohort's tally split into what was repaired and what was left alone.

    Args:
        counted: Every counter the cohort raised, keyed by name.

    Returns:
        The repairs under `repaired` and the census under `left alone`, each name with the
        marker stripped.
    """
    return {"repaired": {name: how_many for name, how_many in counted.items()
                         if not name.endswith(IT_WAS_LEFT_ALONE)},
            "left alone": {name[:-len(IT_WAS_LEFT_ALONE)]: how_many
                           for name, how_many in counted.items()
                           if name.endswith(IT_WAS_LEFT_ALONE)}}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Rehydrate one cohort's hyperosmolar states."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for name, how_many in settled(patient, emr.get(patient["mrn_no"]) or []).items():
            counted[name] = counted.get(name, 0) + how_many
    if counted.get("an order written to the standard the notes discuss") and not dry_run:
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / emr_file, emr)
    return as_the_report_reads(counted)


def main() -> None:
    """Rehydrate every hyperosmolar hyperglycaemic state the corpus under-treats."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
