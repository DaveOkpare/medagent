"""Take the paediatric scaffolding out of eight adult records, and settle two stale pregnancies.

A contact-tracing note written for a child was filed on three adults. Each carries the same three
marks: a diagnosis of "Tuberculosis screening of a child household contact" for a man of 28, 53 or
54; "poor weight gain", which is how a clinic describes a child who is not growing and not how it
describes an adult losing weight; and a weight plotted on a growth chart -- "98.0 kg (BMI 32
kg/m^2), a fall from the 50th to the 15th centile", which is a fifty-four-year-old on a centile
line. The screening itself is right, and all three really are household contacts of a smear-positive
case; it is the age the note is written for that is wrong.

Three anthropometric measures came with the same scaffolding. A head circumference is taken in the
first two years of life and in no adult, and a mid-upper-arm circumference of 13 to 16 cm is severe
acute malnutrition in a small child and impossible beside a body mass index of 24. Eight records
carry one or both, in the chart and in the prose: measurements nobody took, so they come out rather
than being replaced by a figure nobody measured either.

Four more leaked nouns, each built differently from the ones an earlier pass caught: "The child
appears lethargic" of a man of sixty, "Well-appearing boy" of a man of twenty-two, "Infant appears
ill" of a man of thirty-one, "Child appears mildly uncomfortable" of a woman of twenty-three. One
whole record is a different leak: PT000369's ventricular septal defect is written as an infant's --
sweating during feeds, poor weight gain despite high-calorie feeds, failure to thrive -- for a woman
of twenty-three whose own weight that visit is 95 kg.

Two pregnancies in the header outlived the record. PT000725's own note says her "pregnancy is not
currently ongoing"; PT000142's only antenatal visit, sixty days ago, found an empty sac and called
it a threatened miscarriage, and nothing follows it. The other seven records this was measured
against have antenatal care inside the last two months and are left alone.

And one proxy line claims a first visit. PT000274's friend messages "as this is his first time
trying this service" across thirteen sessions.

Usage:
    python src/sampling/let_the_screening_note_be_about_the_adult_screened.py [--dry-run]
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
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

_GAP = r"[\s  ]+"
_HYPHEN = r"[‐-―-]"
_APOSTROPHE = r"['’ʼ]"

# Measurements taken in the first years of life and in no adult. A head circumference is never
# recorded for a grown body, and a mid-upper-arm circumference in a child's range cannot sit beside
# an adult's weight and height, so neither is replaced by a guess -- both come out.
A_MEASURE_ONLY_A_CHILD_IS_GIVEN = ("head_cm", "muac_cm")
AN_ADULT_ARM_IS_WIDER_THAN_CM = 20.0
# Where the prose reports them, so the chart and the note come out together.
AS_THE_MEASURES_ARE_WRITTEN: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000999", 1, "height 156 cm, MUAC 13 cm, head circumference 48 cm.", "height 156 cm."),
    ("PT001422", 1,
     "Weight: 59 kg (~50th percentile for age).\nHeight: 76.6 cm (~55th percentile).\n"
     "Head circumference: 48.0 cm (~52nd percentile).\nMUAC: 14.0 cm.",
     "Weight: 59 kg.\nHeight: 155.6 cm."),
    ("PT001433", 1, "height 158.1 cm, MUAC 15.5 cm.", "height 158.1 cm."),
    ("PT001438", 1, "height 157.1 cm and MUAC 16.0 cm.", "height 157.1 cm."),
    ("PT001441", 1, "height 171.6 cm, MUAC 14.0 cm.", "height 171.6 cm."),
    ("EV000488", 1, "dry mucous membranes, MUAC 13.0 cm.", "dry mucous membranes."),
    ("EV000488", 1, "height 158.5 cm, head circumference 45 cm.", "height 158.5 cm."),
)

# The contact-tracing note's three paediatric marks, and the adult reading of each.
AS_THE_SCREENING_READS: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("PT000211", 17, "subjective", "reports poor weight gain since the last contact screening",
     "reports losing weight since the last contact screening"),
    ("PT000211", 17, "objective",
     "Weight 98.0 kg (BMI 32 kg/m2), a fall from the 50th to the 15th centile since the previous "
     "visit.", "Weight 98.0\u202fkg (BMI 32\u202fkg/m\u00b2), down 4\u202fkg since the previous visit."),
    ("PT000310", 10, "subjective", "a three-week history of cough and poor weight gain",
     "a three\u2011week history of cough and weight loss"),
    ("PT000310", 10, "objective", "weight 71.0 kg (15th centile, down from 50th centile)",
     "weight 71.0 kg (down 5 kg since the previous visit)"),
    ("PT000310", 10, "assessment", "Tuberculosis screening of a child household contact.",
     "Tuberculosis screening of an adult household contact."),
    ("PT000433", 4, "subjective", "a productive cough for three weeks and poor weight gain",
     "a productive cough for three weeks and weight loss"),
    ("PT000433", 4, "objective", "weight 60.9 kg (15th centile, down from 50th centile)",
     "weight 60.9 kg (down 3 kg since the previous visit)"),
    ("PT000433", 4, "assessment", "Tuberculosis exposure - child household contact, moderate risk",
     "Tuberculosis exposure \u2013 adult household contact, moderate risk"),
    # An infant's ventricular septal defect, in a woman of twenty-three weighing 95 kg.
    ("PT000369", 2, "subjective",
     "Kuulani Debela, 18-year-old female, presents with a 4-week history of rapid breathing and "
     "sweating during feeds. She reports poor weight gain despite attempts at high-calorie feeds.",
     "Kuulani Debela, 23-year-old female, presents with a 4\u2011week history of breathlessness "
     "and sweating on exertion. She reports losing weight despite eating well."),
    ("PT000369", 2, "assessment", "early heart failure and failure to thrive",
     "early heart failure and weight loss"),
    # Two more records measuring a grown body against a growth it has finished.
    ("PT001095", 2, "assessment",
     "likely contributing to her poor appetite and failure to thrive. Nutritional intake remains "
     "inadequate for her growth needs.",
     "likely contributing to her poor appetite and weight loss. Nutritional intake remains "
     "inadequate for her needs."),
    ("PT001456", 2, "subjective", "He has gained weight to 61.6 kg, consistent with expected growth.",
     "He has gained weight to 61.6 kg, back to his usual build."),
    # Nouns built differently from the ones an earlier pass caught.
    ("PT000999", 1, "objective", "The child appears lethargic but rousable.",
     "He appears lethargic but rousable."),
    ("PT001432", 1, "objective", "Well-appearing boy, alert and oriented.",
     "Well\u2011appearing man, alert and oriented."),
    ("PT001441", 1, "objective", "Child appears mildly uncomfortable but cooperative.",
     "She appears mildly uncomfortable but cooperative."),
    ("EV000488", 1, "objective", "Infant appears ill, irritable and lethargic.",
     "He appears ill, irritable and lethargic."),
)

# A diagnosis naming the age of somebody else, and the age the record holds.
AS_THE_DIAGNOSIS_IS_NAMED: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000211", 17, "Tuberculosis screening of a child household contact",
     "Tuberculosis screening of an adult household contact"),
    ("PT000310", 10, "Tuberculosis screening of a child household contact",
     "Tuberculosis screening of an adult household contact"),
    ("PT000433", 4, "Tuberculosis screening of a child household contact",
     "Tuberculosis screening of an adult household contact"),
)

# A header the record has outlived, and what it should read instead.
AS_THE_HEADER_SHOULD_READ: Dict[str, Dict[str, Optional[str]]] = {
    # Her own note, ten months ago: "her pregnancy is not currently ongoing".
    "PT000725": {"pregnancy_status": "History of prior pregnancy (not currently pregnant or "
                                     "breastfeeding)"},
    # Her only antenatal visit found an empty sac at sixty days and nothing follows it.
    "PT000142": {"pregnancy_status": "History of prior pregnancy (not currently pregnant or "
                                     "breastfeeding)"},
    # Thirteen sessions stand behind the first visit this claims.
    "PT000274": {"proxy_details": "A retired friend and former colleague who visits him weekly is "
                                  "messaging on his behalf, because he finds the interface "
                                  "unfamiliar"},
}


def however_it_is_written(phrase: str) -> re.Pattern:
    """A pattern matching `phrase` whatever spaces, hyphens and apostrophes the text used.

    Args:
        phrase: The sentence or fragment to match, written with ASCII punctuation and `~` for the
            approximate sign the notes use.

    Returns:
        The compiled pattern.
    """
    words = []
    for word in phrase.split(" "):
        escaped = re.escape(word)
        escaped = re.sub(r"\\?-", _HYPHEN, escaped)
        escaped = re.sub(r"\\?'", _APOSTROPHE, escaped)
        escaped = escaped.replace(re.escape("~"), "[≈~]?")
        escaped = escaped.replace(re.escape("m2"), "m(?:2|²)")
        words.append(escaped)
    return re.compile(_GAP.join(words).replace(_GAP + r"\\n", r"\s*\n\s*"))


def _the_event(events: Any, event_index: int) -> Dict[str, Any]:
    """The event whose own metadata gives this index, or an empty event where there is none."""
    for event in events or ():
        if (event.get("metadata") or {}).get("event_index") == event_index:
            return event
    return {}


def the_readings_applied(emr: Dict[str, Any], tally: Counter) -> int:
    """Rewrite every hand-read passage of this cohort.

    Args:
        emr: One cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many fields changed.
    """
    changed = 0
    for table, what in ((AS_THE_SCREENING_READS, "a passage written for a child"),
                        (AS_THE_MEASURES_ARE_WRITTEN, "a measurement only a child is given")):
        for entry in table:
            mrn, event_index = entry[0], entry[1]
            fields = (entry[2],) if len(entry) == 5 else ("objective",)
            written, instead = entry[-2], entry[-1]
            note = (_the_event(emr.get(mrn), event_index).get("note") or {}).get("note") or {}
            for field in fields:
                text = note.get(field)
                if not isinstance(text, str):
                    continue
                settled = however_it_is_written(written).sub(instead.replace("\\", "\\\\"), text)
                if settled != text:
                    note[field] = settled
                    tally[what] += 1
                    changed += 1
    return changed


def the_diagnoses_renamed(emr: Dict[str, Any], tally: Counter) -> int:
    """Name each screening diagnosis for the age of the patient it is filed on."""
    changed = 0
    for mrn, event_index, written, instead in AS_THE_DIAGNOSIS_IS_NAMED:
        metadata = _the_event(emr.get(mrn), event_index).get("metadata") or {}
        for diagnosis in metadata.get("diagnoses") or ():
            if diagnosis.get("name") == written:
                diagnosis["name"] = instead
                tally["a diagnosis naming somebody else's age"] += 1
                changed += 1
    return changed


def the_child_measures_cleared(patients: Any, emr: Dict[str, Any], tally: Counter) -> int:
    """Take a head circumference and a child's arm circumference out of every adult's chart.

    Args:
        patients: The cohort's patients, read for their ages.
        emr: The cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many measurements were cleared.
    """
    ages = {patient["mrn_no"]: patient.get("age") or 0 for patient in patients}
    cleared = 0
    for mrn, events in emr.items():
        if ages.get(mrn, 0) < 18:
            continue
        for event in events:
            vitals = event.get("vitals") or {}
            for measure in A_MEASURE_ONLY_A_CHILD_IS_GIVEN:
                figure = vitals.get(measure)
                if figure is None:
                    continue
                if measure == "muac_cm" and figure >= AN_ADULT_ARM_IS_WIDER_THAN_CM:
                    continue
                vitals[measure] = None
                tally["a child's measurement on an adult's chart"] += 1
                cleared += 1
    return cleared


def the_headers_settled(patients: Any, tally: Counter) -> int:
    """Put right each header line the record has outlived."""
    changed = 0
    for patient in patients:
        for field, instead in (AS_THE_HEADER_SHOULD_READ.get(patient["mrn_no"]) or {}).items():
            if patient.get(field) == instead:
                continue
            patient[field] = instead
            tally["a header line the record has outlived"] += 1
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
    patient_file, emr_file = COHORT_FILES[cohort]
    patient_path = DATA_DIR / patient_file
    emr_path = DATA_DIR / emr_file
    patients = json.loads(patient_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    in_the_chart = (the_readings_applied(emr, tally) + the_diagnoses_renamed(emr, tally)
                    + the_child_measures_cleared(patients, emr, tally))
    in_the_header = the_headers_settled(patients, tally)
    if not dry_run:
        if in_the_chart:
            write(emr_path, emr)
        if in_the_header:
            write(patient_path, patients)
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
