"""
Takes the childhood diarrhoea plans out of eight adults' summaries, and recomputes the forty-four
body-mass indices a note states against figures that give another.

Two faults about a body the record describes twice and once wrongly.

Eight planned summaries close an adult's diarrhoea with one of the WHO's childhood plans: "plan C:
IV Ringer's lactate 100 mL/kg in two phases with reassessment, then ORS and zinc" for a man of
eighty-nine, "plan A: extra fluids and ORS after each loose stool, continue feeding" for a woman of
twenty-seven. Plan A, B and C are the IMCI classification, read off a child's skin pinch and
drinking, and the findings that go with them are written the same way -- "drinks poorly",
"irritable then lethargic". The notes beneath these summaries are already written for the adults
they belong to: Ringer's lactate a litre at a time eight-hourly, a blood pressure, a weight in
kilograms, no zinc. So the summaries are brought to what their own notes say.

Forty-four notes state a body-mass index that the weight and the height in the same sentence do
not give: "weight 95 kg, height 158 cm, BMI 31" is 38.1, and one says a man of forty-four
kilograms has a "BMI recorded in the overweight range". The weight is the figure the record stores
in its own field and the index is derived from it, so the index is recomputed and the weight left
alone.

A plan letter is told from the verb by the colon after it. "plan C:" and "plan A:" introduce the
classification; "plan a review at 6 months", "plan a permanent arteriovenous fistula" and "Plan a
repeat malaria smear" are somebody planning something, and four records read that way.

Usage:
    python src/sampling/let_the_summary_and_the_index_read_for_this_body.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# Below this age the childhood plans are the right ones.
A_CHILD_IS_UNDER = 16.0

# A childhood plan names itself with a letter and a colon. Without the colon the word is the verb:
# "plan a review at 6 months", "plan a permanent arteriovenous fistula", "Plan a repeat malaria
# smear". Four records in the corpus read that way and none of them is a classification.
A_CHILDHOOD_PLAN = re.compile(r"\bplan [ABC]:", re.IGNORECASE)


def a_childhood_plan_is_named_in(prose: str) -> bool:
    """Whether a passage names one of the WHO's childhood dehydration plans.

    Args:
        prose: The passage.

    Returns:
        `True` where a plan letter is followed by the colon that introduces its treatment, and
        `False` where "plan" is the verb.
    """
    return bool(A_CHILDHOOD_PLAN.search(prose))

# Each childhood plan as a summary writes it, and what the note beneath it actually did. The
# findings move with the plan, because "drinks poorly" and "skin pinch returns slowly" are read off
# a child in the same classification.
AS_AN_ADULT_IS_TREATED = (
    ("Irritable then lethargic, sunken eyes, drinks poorly, skin pinch returns slowly. Diagnosed "
     "with Acute watery diarrhoea with severe dehydration; plan C: IV Ringer's lactate 100 mL/kg "
     "in two phases with reassessment, then ORS and zinc.",
     "Lethargic with sunken eyes, dry mucosa and a skin pinch that returns slowly, unable to keep "
     "fluids down. Diagnosed with Acute watery diarrhoea with severe dehydration; intravenous "
     "Ringer's lactate 1000 mL eight-hourly until rehydrated, with mental state, urine output and "
     "skin turgor reassessed, then oral rehydration salts."),
    ("Diagnosed with Acute watery diarrhoea without dehydration; plan A: extra fluids and ORS "
     "after each loose stool, continue feeding.",
     "Diagnosed with Acute watery diarrhoea without dehydration; oral rehydration salts and extra "
     "clear fluids after each loose stool, with the usual diet continued."),
)

# A note stating a weight, a height and an index together. The index is derived from the other two.
A_STATED_INDEX = re.compile(
    r"(weight[^.;\n]{0,40}?)(\d{2,3}(?:\.\d)?)(\s*kg[^.;\n]{0,60}?height[^.;\n]{0,24}?)"
    r"(\d{2,3}(?:\.\d)?)(\s*cm[^.;\n]{0,40}?BMI[^\d]{0,12})(\d{2}(?:\.\d)?)", re.IGNORECASE)
# How far a stated index may sit from the one its own figures give before it is wrong rather than
# rounded.
AN_INDEX_IS_ROUNDED_WITHIN = 1.0

# The one index stated in words rather than figures, and what the figures beside it say.
AN_INDEX_IN_WORDS = {
    "EV000164": ((20, "BMI recorded in the overweight range per chart",
                  "BMI 14.8 kg/m², underweight"),),
}


def _as_it_reads(value: float) -> str:
    """One index as a note writes it: a tenth, with no trailing zero."""
    return f"{value:.1f}"


def the_index_recomputed(prose: str) -> Tuple[str, int]:
    """One passage with every stated index recomputed from the figures beside it.

    Args:
        prose: The passage as the note holds it.

    Returns:
        The passage, and how many indices changed.
    """
    changed = 0

    def one(found: "re.Match[str]") -> str:
        nonlocal changed
        weight, height = float(found.group(2)), float(found.group(4))
        if height <= 0:
            return found.group(0)
        index = weight / (height / 100) ** 2
        if abs(index - float(found.group(6))) <= AN_INDEX_IS_ROUNDED_WITHIN:
            return found.group(0)
        changed += 1
        return (found.group(1) + found.group(2) + found.group(3) + found.group(4)
                + found.group(5) + _as_it_reads(index))

    return A_STATED_INDEX.sub(one, prose), changed


def the_summaries_settled(patient: Dict[str, Any]) -> int:
    """Bring one adult's planned summaries to the treatment their own notes gave, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.

    Returns:
        How many summaries changed.
    """
    if float(patient.get("age") or 0) < A_CHILD_IS_UNDER:
        return 0
    changed = 0
    for entry in patient.get("expected_event_timeline") or []:
        written = str(entry.get("encounter_summary") or "")
        settled = written
        for was, instead in AS_AN_ADULT_IS_TREATED:
            settled = settled.replace(was, instead)
        if settled != written:
            entry["encounter_summary"] = settled
            changed += 1
    return changed


def the_notes_settled(mrn: str, encounters: Any) -> int:
    """Recompute every index one record's notes state, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many passages changed.
    """
    changed = 0
    for encounter in encounters or []:
        body = (encounter.get("note") or {}).get("note") or {}
        for field, written in list(body.items()):
            if not isinstance(written, str):
                continue
            settled, moved = the_index_recomputed(written)
            for event, was, instead in AN_INDEX_IN_WORDS.get(mrn) or ():
                if encounter["metadata"]["event_index"] == event and was in settled:
                    settled, moved = settled.replace(was, instead), moved + 1
            if moved:
                body[field] = settled
                changed += moved
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's summaries and indices."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    summaries = sum(the_summaries_settled(patient) for patient in patients)
    indices = sum(the_notes_settled(patient["mrn_no"], emr.get(patient["mrn_no"]))
                  for patient in patients)
    counted = {"a childhood plan taken out of an adult's summary": summaries,
               "a body-mass index recomputed from the figures beside it": indices}
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        if summaries:
            write(DATA_DIR / patients_file, patients)
        if indices:
            write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Let the summary and the index read for this body."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
