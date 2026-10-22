"""Make each note state the weight its own chart recorded.

Fifty vitals lines quote a weight the encounter's own `vitals` block contradicts, by anything
from eleven to forty-eight kilograms. The stored figure is the trustworthy one: every stored
weight sits at a possible body mass index for the stored height, while the prose carries
template defaults -- "weight 78.0 kg" appears in twenty-three different records, and "85.0",
"95.0" and "68.0" in most of the rest. So the prose is brought to the chart, not the other way
round.

Two of those lines are a transposition rather than a default. PT000880 reads "PR 66.2 bpm ...
weight 85.0 kg" where the chart holds a pulse of 85 and a weight of 66.2, and PT000898 reads
"SpO2 64.8% ... weight 78.0 kg" against a saturation of 78 and a weight of 64.8: the two numbers
were written into each other's slots, so both are put back.

A body mass index quoted beside a corrected weight is recomputed from the stored weight and
height rather than left to describe the weight that has gone, and a dose justified by the old
weight follows the new one.

Records whose whole note is a child's case wearing adult biodata are not treated here. Their
weight is the least of what is wrong with them; they are rewritten by hand.

Usage:
    python src/sampling/let_the_note_weigh_the_body_the_chart_weighed.py [--dry-run]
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

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

_GAP = r"[\s‑‐  ]*"
# A weight the clinician measured, as opposed to one they watched change.
A_MEASURED_WEIGHT = re.compile(
    r"(?<![a-z])(weigh(?:s|t|ing)?" + _GAP + r"(?:was|of|:|\s)?" + _GAP + r")"
    r"(\d+(?:\.\d+)?)(" + _GAP + r"kg)", re.IGNORECASE)
# A weight that rose or fell is a finding about the illness, not a measurement of the body.
IT_IS_A_WEIGHT_THAT_CHANGED = re.compile(
    r"(loss|gain|lost|gained|rise|rises|increase|increases|drop|fell|down|up|↓|↑"
    r"|beyond|over|/day|per day|monitor)", re.IGNORECASE)
# A birth weight belongs to the baby, not to the mother whose record holds it.
IT_IS_THE_BABYS = re.compile(r"(infant|neonate|newborn|baby|delivered|Apgar|birth)", re.IGNORECASE)
# How far prose may sit from the chart before it is quoting a different body.
THE_SAME_BODY_WITHIN_KG = 10.0

A_BODY_MASS_INDEX = re.compile(r"(BMI" + _GAP + r"(?:of" + _GAP + r")?≈?" + _GAP + r")(\d+(?:\.\d+)?)",
                               re.IGNORECASE)
CENTIMETRES_PER_METRE = 100.0

# Records whose entire note is a paediatric case: excluded, and rewritten by hand.
A_CHILDS_CASE_IN_AN_ADULT_RECORD = (
    "PT000782", "PT000982", "PT001096", "PT001209", "PT001421", "PT001428", "PT001429",
    "PT001440", "PT001442", "PT001455",
)

# Numbers written into the wrong slot of a vitals line, as (patient, event, written, instead).
AS_THE_VITAL_WAS_TRANSPOSED: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000880", 1, "PR 66.2 bpm", "PR 85 bpm"),
    ("PT000898", 1, "SpO2 64.8% on room air", "SpO2 78% on room air"),
)

# A dose whose own prose justifies it by a weight the chart contradicts. Aciclovir for suspected
# herpes encephalitis is 10 mg/kg eight-hourly, so the figure follows the body that was weighed.
AS_THE_DOSE_FOLLOWS_THE_BODY: Tuple[Tuple[str, int, str, str, float], ...] = (
    ("PT000826", 1, "IV acyclovir 850 mg every 8 hours (dose based on weight 85 kg)",
     "IV acyclovir 630 mg every 8 hours (dose based on weight 63 kg)", 630.0),
)

# Two stays where the admission weight is not the figure the later day wants. A nine-year-old
# diuresed out of anasarca leaves lighter than she arrived, not sixteen kilograms heavier; and
# four days of tuberculosis treatment move a weight by very little, in neither direction by ten
# kilograms, so the day the note calls a rise is brought back to the body that was admitted.
AS_THE_STAY_CHANGED_THE_BODY: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000741", 2, "Day 5 \u2013 Clinically stable, weight 45.3\u202fkg",
     "Day 5 \u2013 Clinically stable, weight 24.6\u202fkg after diuresis"),
    ("PT001168", 1, "Weight measured 45.2\u202fkg (up from 55.9\u202fkg on admission)",
     "Weight measured 55.4\u202fkg, little changed from the 55.9\u202fkg on admission"),
    ("PT001168", 1, "Discharge weight 45.4\u202fkg", "Discharge weight 55.4\u202fkg"),
)


def the_figure_written(value: float, as_written: str) -> str:
    """The stored figure, written to the precision the prose it replaces used.

    Args:
        value: The stored measurement.
        as_written: The figure being replaced, whose shape is kept.

    Returns:
        The number as text.
    """
    if "." in as_written or value != int(value):
        return f"{value:.1f}"
    return str(int(value))


def the_weights_corrected(written: str, stored_kg: float, height_cm: Optional[float]) -> str:
    """One note field with every measured weight brought to the stored one.

    Args:
        written: The field as stored.
        stored_kg: The weight the encounter's chart holds.
        height_cm: The stored height, for any body mass index quoted beside the weight.

    Returns:
        The field, corrected.
    """
    corrected = False

    def one_weight(found: re.Match) -> str:
        nonlocal corrected
        opening, figure, unit = found.groups()
        around = written[max(0, found.start() - 60):found.end() + 20]
        if IT_IS_A_WEIGHT_THAT_CHANGED.search(around) or IT_IS_THE_BABYS.search(around):
            return found.group(0)
        if abs(float(figure) - stored_kg) <= THE_SAME_BODY_WITHIN_KG:
            return found.group(0)
        corrected = True
        return f"{opening}{the_figure_written(stored_kg, figure)}{unit}"

    settled = A_MEASURED_WEIGHT.sub(one_weight, written)
    if not corrected or not height_cm:
        return settled
    index = stored_kg / (height_cm / CENTIMETRES_PER_METRE) ** 2
    return A_BODY_MASS_INDEX.sub(
        lambda found: f"{found.group(1)}{the_figure_written(index, found.group(2))}", settled)


def however_it_is_spaced(phrase: str) -> re.Pattern:
    """A pattern matching `phrase` whatever kind of space the stored text used.

    Notes written through this corpus mix ordinary spaces with narrow and non-breaking ones, so a
    literal from a hand table matches nothing unless every gap in it is allowed to vary.

    Args:
        phrase: The sentence or fragment to match.

    Returns:
        The compiled pattern.
    """
    return re.compile(_GAP.join(re.escape(word) for word in phrase.split()))


def the_passage_rewritten(written: str, was: str, instead: str) -> str:
    """`written` with the passage `was` replaced by `instead`, however `was` was spaced."""
    return however_it_is_spaced(was).sub(instead.replace("\\", "\\\\"), written)


def _the_note(event: Dict[str, Any]) -> Dict[str, Any]:
    """The note's own fields, which sit one level inside `note`."""
    return (event.get("note") or {}).get("note") or {}


def the_hand_readings_applied(mrn: str, event: Dict[str, Any], tally: Counter) -> int:
    """Apply the transposed vitals and the weight-justified dose for this event.

    Args:
        mrn: The patient's medical record number.
        event: One EMR event, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many fields changed.
    """
    index = (event.get("metadata") or {}).get("event_index")
    changed = 0
    note = _the_note(event)
    for patient, at, written, instead in AS_THE_VITAL_WAS_TRANSPOSED:
        if patient != mrn or at != index:
            continue
        for field, text in note.items():
            if not isinstance(text, str):
                continue
            settled = the_passage_rewritten(text, written, instead)
            if settled != text:
                note[field] = settled
                tally["a vital written into the weight's slot"] += 1
                changed += 1
    for patient, at, written, instead in AS_THE_STAY_CHANGED_THE_BODY:
        if patient != mrn or at != index:
            continue
        for field, text in note.items():
            if not isinstance(text, str):
                continue
            settled = the_passage_rewritten(text, written, instead)
            if settled != text:
                note[field] = settled
                tally["a stay whose later weight contradicts the one admitted"] += 1
                changed += 1
    for patient, at, written, instead, dosage in AS_THE_DOSE_FOLLOWS_THE_BODY:
        if patient != mrn or at != index:
            continue
        for field, text in note.items():
            if not isinstance(text, str):
                continue
            settled = the_passage_rewritten(text, written, instead)
            if settled != text:
                note[field] = settled
                tally["a dose justified by a weight the chart contradicts"] += 1
                changed += 1
        for order in event.get("medications") or ():
            if "acyclovir" in (order.get("drug_name") or "").lower() and order["dosage"] != dosage:
                order["dosage"] = dosage
                changed += 1
    return changed


def the_notes_settled(emr: Dict[str, Any], tally: Counter) -> int:
    """Bring every note's measured weight to the weight its own encounter recorded.

    Args:
        emr: The cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many fields changed.
    """
    changed = 0
    for mrn, events in emr.items():
        for event in events:
            changed += the_hand_readings_applied(mrn, event, tally)
            if mrn in A_CHILDS_CASE_IN_AN_ADULT_RECORD:
                continue
            vitals = event.get("vitals") or {}
            stored_kg = vitals.get("weight_kg")
            if not stored_kg:
                continue
            note = _the_note(event)
            for field, written in note.items():
                if not isinstance(written, str):
                    continue
                settled = the_weights_corrected(written, stored_kg, vitals.get("height_cm"))
                if settled != written:
                    note[field] = settled
                    tally["a note quoting a weight its own chart contradicts"] += 1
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
    _, emr_file = COHORT_FILES[cohort]
    path = DATA_DIR / emr_file
    emr = json.loads(path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    if the_notes_settled(emr, tally) and not dry_run:
        write(path, emr)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} fields corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
