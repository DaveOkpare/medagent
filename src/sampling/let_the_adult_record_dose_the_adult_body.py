"""Rewrite the fourteen records whose prose is a child's case worn by an adult.

The weights in these notes are not a stray figure: the arithmetic built on them is paediatric
all the way down. PT001428 is prescribed "ibuprofen 210 mg", which is 7.5 mg/kg of the 28 kg the
note claims for a twenty-one-year-old; PT001429 gets "paracetamol 420 mg", 15 mg/kg of the same
28 kg; PT001096 gets "ceftriaxone 1.3 g", 80 mg/kg of 16 kg. PT001455 is given both doses as
"15 mg/kg (approximately 380 mg)" and "7.5 mg/kg (approximately 190 mg)" in so many words. Three
records go further and name the age -- a 13-month-old in a forty-five-year-old man, a 19-month-old
in a sixty-two-year-old, a 17-month-old in a man of eighty-six -- and bring a parent along to
give the history for a patient whose header says they are querying for themselves.

So each is read back as the adult the biodata describes: the weight the chart recorded, the fixed
adult dose in the prose and in the order beside it, the patient as their own historian, and a
pulse and respiratory rate an adult body would produce. Where a paediatric measure has no adult
meaning it goes -- a mid-upper-arm circumference of 18 cm is severe wasting in a toddler and
nothing at all in a thirty-one-year-old of 64.9 kg -- and where the advice was addressed to a
caregiver it is addressed to the patient.

PT001133 was found by its words rather than by its doses. An eighty-one-year-old man's anaphylaxis
opens "Parent reports that Modou", reads his glucose as "acceptable for diabetic child", refers
him to a paediatric clinic and discharges him "with parents" -- and the doses underneath are the
six-to-twelve-year bands throughout: adrenaline at 0.3 mg where an adult takes 0.5, chlorphenamine
at 6 mg where an adult takes 10, cetirizine at 5 mg and an auto-injector at 0.15 mg. His
consultation type is "Adult child querying for an elderly parent", so the person reporting is his
child and not his parent. The saline bolus of 600 mL is ten millilitres of his own 61.9 kg and the
hydrocortisone of 200 mg is already the adult dose, so neither moves.

PT001095 and PT001207 are one template on two bodies, and the template is a toddler's. Both are
women in their fifties brought in unresponsive and sweating after swallowing somebody else's
glibenclamide, which is the classic paediatric accidental ingestion, and their planned summaries
both call the drug "her grandmother's" -- a grandmother of fifty-one or fifty-seven would be in
her late nineties. Their own notes already say "a relative", which is the word the summaries come
to in `let_the_plan_restate_the_record_it_was_built_from`. What is left here is the dose and the
words: PT001207's assessment reads "hypoglycaemic coma in a toddler", its follow-up is a paediatric
clinic and its escalation a paediatric nephrology centre, and its dextrose bolus of 21 mL with an
infusion at 5 mL/kg/hour is a child's. PT001095's second visit gives "32 mL (approximately
2 mL/kg)", which is the paediatric rule its own first visit has already outgrown -- that visit
reads "150 mL of 10 % dextrose IV bolus (0.26 g/kg)", so the adult figure is the record's own.

Nothing is deleted whole. Every one of these records is a sound clinical story about the wrong
body, and the story is kept.

Usage:
    python src/sampling/let_the_adult_record_dose_the_adult_body.py [--dry-run]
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
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

_GAP = r"[\s  ]+"
_HYPHEN = r"[‐-―-]"
_APOSTROPHE = r"['’ʼ]"

# What each record should say, as (field, written, instead). The openings are rewritten rather
# than trimmed, so a sentence never loses the clause that made it a sentence.
AS_THE_RECORD_SHOULD_READ: Dict[str, Tuple[Tuple[str, str, str], ...]] = {
    "PT000782": (
        ("subjective",
         "Mother brings Fidele, a 13-month-old, to the Emergency Department reporting that about "
         "20 minutes before arrival the child developed sudden, widespread hives",
         "Fidele reached the Emergency Department about 20 minutes after the sudden onset of "
         "widespread hives"),
        ("objective", "PR 150 bpm, RR 32/min", "PR 128 bpm, RR 28/min"),
        ("objective", "Weight 58.1 kg (down from baseline 12.1 kg)", "Weight 58.1 kg"),
        ("assessment",
         "mast cell activation. Background GERD remains stable and is not contributing to the "
         "acute picture. No evidence",
         "mast cell activation. No evidence"),
        ("plan", "IM adrenaline 0.1 mg (1:1000)", "IM adrenaline 0.5 mg (1:1000)"),
        ("plan", "(0.9% saline 20 mL/kg) already administered",
         "(0.9% saline 500 mL) already administered"),
        ("plan", "Chlorphenamine 2 mg IV every 8 h for 24 h; Hydrocortisone 40 mg IV every 6 h",
         "Chlorphenamine 10 mg IV every 8 h for 24 h; Hydrocortisone 200 mg IV every 6 h"),
        ("plan", "arrange referral to paediatric allergy clinic",
         "arrange referral to the allergy clinic"),
        ("plan", "Record this episode in the child's long-term health record",
         "Record this episode in his long-term health record"),
    ),
    "PT001207": (
        ("assessment", "hypoglycaemic coma in a toddler with impaired renal clearance",
         "hypoglycaemic coma with impaired renal clearance"),
        ("plan", "21 mL bolus over 5 min followed by continuous infusion at 5 mL/kg/hour for 24 h",
         "150 mL bolus over 5 min followed by a continuous infusion for 24 h"),
        ("plan", "Arrange follow-up in the paediatric outpatient clinic within 48 h",
         "Arrange follow-up in the outpatient clinic within 48 h"),
        ("plan", "urgent referral to the regional paediatric nephrology centre",
         "urgent referral to the regional nephrology centre"),
    ),
    "PT001095": (
        ("plan", "an initial bolus of 32 mL (approximately 2 mL/kg)",
         "an initial bolus of 150 mL (approximately 0.26 g/kg)"),
    ),
    "PT001133": (
        ("subjective", "Parent reports that Modou suddenly developed",
         "Modou's adult child reports that he suddenly developed"),
        ("objective", "(acceptable for diabetic child)",
         "(acceptable for a patient with diabetes)"),
        ("plan", "Administer IM adrenaline 0.3 mg (1:1000)",
         "Administer IM adrenaline 0.5 mg (1:1000)"),
        ("plan", "Give chlorphenamine 6 mg IV", "Give chlorphenamine 10 mg IV"),
        ("plan", "oral antihistamine (cetirizine 5 mg daily) and educate caregivers",
         "oral antihistamine (cetirizine 10 mg daily) and educate him and his adult child"),
        ("plan", "Provide adrenaline auto-injector (0.15 mg)",
         "Provide adrenaline auto-injector (0.3 mg)"),
        ("plan", "schedule follow-up in paediatric clinic within 2 weeks.",
         "schedule follow-up within 2 weeks."),
        ("plan", "Discharge with parents instructed to seek immediate care",
         "Discharged with instructions to seek immediate care"),
    ),
    "PT000982": (
        ("hospital_course_narrative", "weight rose to 29.2 kg", "weight rose to 61.2 kg"),
        ("discharge_condition", "weight 31.4 kg", "weight 62.0 kg"),
    ),
    "PT001096": (
        ("hospital_course_narrative", "SpO2 97% on room air, weight 16.0 kg",
         "SpO2 97% on room air, weight 58.4 kg"),
        ("hospital_course_narrative", "tolerating normal diet, weight 17.2 kg",
         "tolerating normal diet, weight 58.9 kg"),
        ("hospital_course_narrative", "started on ceftriaxone 1.3 g IV once daily and Ringer's "
                                      "lactate 480 mL IV every 8 h",
         "started on ceftriaxone 2 g IV once daily and Ringer's lactate 1000 mL IV every 8 h"),
        ("post_discharge_plan", "Ciprofloxacin for 3 days, ORS, continue feeding, zinc for "
                                "children, review in 2 days",
         "Ciprofloxacin for 3 days, oral rehydration solution, continue eating, review in 2 days"),
    ),
    "PT001209": (
        ("hospital_course_narrative", "Clinical state stable, weight 23.5 kg",
         "Clinical state stable, weight 62.8 kg"),
        ("hospital_course_narrative", "CRP 12 mg/L, weight 23.6 kg", "CRP 12 mg/L, weight 63.5 kg"),
    ),
    "PT001421": (
        ("assessment", "(Gustilo type II) in a 19-month-old with underlying dyslipidaemia",
         "(Gustilo type II) in a man of sixty-two"),
        ("daily_notes", "IV cefazolin 0.35 g q8h, tetanus-diphtheria toxoid 0.5 mL IM, morphine "
                        "1 mg IV q6h were started",
         "IV cefazolin 2 g q8h, tetanus-diphtheria toxoid 0.5 mL IM, morphine 5 mg IV q6h were "
         "started"),
        ("observations", "PR 125 bpm, RR 32/min", "PR 104 bpm, RR 22/min"),
    ),
    "PT001428": (
        ("subjective", "Mulugeta was brought in by his parent who reports recurrent unilateral",
         "Mulugeta attends reporting recurrent unilateral"),
        ("objective", "SpO\u2082 98% on room air, weight 28.0 kg",
         "SpO\u2082 98% on room air, weight 59.0 kg"),
        ("plan", "Ibuprofen 210 mg PO three times daily", "Ibuprofen 400 mg PO three times daily"),
    ),
    "PT001429": (
        ("subjective", "Bethlehem was brought in by her mother who reports that the child has had "
                       "a severe, throbbing headache",
         "Bethlehem attends the Emergency Department reporting a severe, throbbing headache"),
        ("subjective", "No known drug allergies. Not pregnant (not applicable).",
         "No known drug allergies. A urine pregnancy test is negative."),
        ("objective", "Weight 28.0 kg, height 156.3 cm", "Weight 56.3 kg, height 156.3 cm"),
        ("plan", "paracetamol 420 mg orally q6h for 3 days", "paracetamol 1 g orally q6h for 3 days"),
        ("plan", "Advise mother to keep a headache diary", "Advise her to keep a headache diary"),
    ),
    "PT001440": (
        ("subjective", "Tobi was brought in by a parent who reports greasy",
         "Tobi attends reporting greasy"),
        ("objective", "SpO2 98% on room air, weight 18.0 kg, height 178.6 cm. Child is afebrile",
         "SpO2 98% on room air, weight 63.8 kg, height 178.6 cm. He is afebrile"),
        ("plan", "Tinidazole 900 mg orally as a single dose", "Tinidazole 2 g orally as a single dose"),
    ),
    "PT001442": (
        ("subjective",
         "The mother brought Margaret, a 14-month-old girl, to the primary health centre after "
         "witnessing a sudden choking episode while she was eating about 45 minutes before "
         "arrival. The child stopped speaking, was unable to cough effectively and became bluish. "
         "The mother is anxious and would like to understand",
         "Margaret was brought to the primary health centre by a neighbour who witnessed her "
         "choking while eating about 45 minutes before arrival. She stopped speaking, was unable "
         "to cough effectively and became bluish. She is anxious and would like to understand"),
        ("objective",
         "PR 125 bpm, Temp 37.2°C, RR 36/min, SpO2 88% on room air, weight 11.0 kg, "
         "height 165.5 cm. The child was in severe respiratory distress",
         "PR 118 bpm, Temp 37.2°C, RR 28/min, SpO2 88% on room air, weight 58.9 kg, "
         "height 165.5 cm. She was in severe respiratory distress"),
        ("objective", "Immediate airway manoeuvres (back blows, chest thrusts) were unsuccessful",
         "Immediate airway manoeuvres (back blows, abdominal thrusts) were unsuccessful"),
        ("plan", "demonstrate and practise infant choking first-aid (back blows, chest thrusts) "
                 "with the parents; provide written hand-out in Luganda",
         "demonstrate and practise choking first-aid (back blows, abdominal thrusts) with her and "
         "her household; provide written hand-out in Luganda"),
        ("plan", "no cough or wheeze, and caregiver confidence in first-aid",
         "no cough or wheeze, and confidence in first-aid"),
    ),
    "PT001455": (
        ("subjective",
         "The mother reports that Trevor fell during a school sports day about three hours ago, "
         "landing on his left foot.",
         "Trevor reports that he fell during a community football match about three hours ago, "
         "landing on his left foot."),
        ("subjective", "She denies any loss of consciousness, open wound, numbness or tingling and "
                       "reports no fever",
         "He denies any loss of consciousness, open wound, numbness or tingling and reports no fever"),
        ("objective", "He weighs 25.0 kg, is 175.7 cm tall and has a mid-upper-arm circumference "
                      "of 18.0 cm.",
         "He weighs 64.9 kg and is 175.7 cm tall."),
        ("plan", "The child should follow a RICE regimen", "He should follow a RICE regimen"),
        ("plan", "Analgesia is provided with paracetamol 15 mg/kg (approximately 380 mg) orally "
                 "every six hours as required for pain or fever, and ibuprofen 7.5 mg/kg "
                 "(approximately 190 mg) orally every six hours if inflammation persists.",
         "Analgesia is provided with paracetamol 1 g orally every six hours as required for pain, "
         "and ibuprofen 400 mg orally every six hours if inflammation persists."),
        ("plan", "The mother was educated to monitor for increasing pain",
         "He was advised to watch for increasing pain"),
    ),
    "EV000479": (
        ("hospital_course_narrative", "Sani Gambo, 17-month-old male, was brought in by his parents",
         "Sani Gambo, 86-year-old male, was brought in by his family"),
        ("hospital_course_narrative",
         "Empirical ceftriaxone 0.75 g IV once daily, 0.9 % saline 190 mL bolus, and paracetamol "
         "140 mg PO q6h were started",
         "Empirical ceftriaxone 2 g IV once daily, 0.9 % saline 500 mL bolus, and paracetamol 1 g "
         "PO q6h were started"),
    ),
}

# The orders beside those sentences, as (drug, dosage, unit, frequency or None to leave it).
AS_THE_ADULT_IS_PRESCRIBED: Dict[str, Tuple[Tuple[str, float, str, Optional[str]], ...]] = {
    "PT001133": (("adrenaline (epinephrine) 1:1000", 0.5, "mg", None),
                 ("chlorphenamine", 10.0, "mg", None)),
    "PT001095": (("dextrose 10%", 150.0, "mL", None),),
    "PT001207": (("dextrose 10%", 150.0, "mL", None),),
    "PT000782": (("adrenaline", 0.5, "mg", None), ("sodium chloride", 500.0, "mL", None),
                 ("chlorphenamine", 10.0, "mg", None), ("hydrocortisone", 200.0, "mg", None)),
    "PT001096": (("ceftriaxone", 2.0, "g", None), ("Ringer's lactate", 1000.0, "mL", None)),
    "PT001421": (("cefazolin", 2.0, "g", None), ("morphine", 5.0, "mg", None)),
    "PT001428": (("ibuprofen", 400.0, "mg", None),),
    "PT001429": (("paracetamol", 1000.0, "mg", None),),
    "PT001440": (("tinidazole", 2.0, "g", None),),
    "PT001455": (("paracetamol", 1000.0, "mg", "four times daily"),
                 ("ibuprofen", 400.0, "mg", "four times daily")),
    "EV000479": (("ceftriaxone", 2.0, "g", None), ("sodium chloride", 500.0, "mL", None),
                 ("paracetamol", 1000.0, "mg", None)),
}

# Vitals an adult body would produce, where the chart recorded an infant's.
AS_THE_ADULT_BODY_MEASURES: Dict[str, Dict[str, Any]] = {
    "PT000782": {"PR": 128, "RR": 28},
    "PT001421": {"PR": 104, "RR": 22},
    "PT001442": {"PR": 118, "RR": 28},
    "PT001455": {"muac_cm": None},
}

THE_RECORDS_REWRITTEN = tuple(AS_THE_RECORD_SHOULD_READ)


def however_it_is_written(phrase: str) -> re.Pattern:
    """A pattern matching `phrase` whatever spaces, hyphens and apostrophes the text used.

    Notes in this corpus mix ordinary spaces with narrow and non-breaking ones, plain hyphens with
    non-breaking ones, and both kinds of apostrophe, so a plain literal matches nothing.

    Args:
        phrase: The sentence or fragment to match, written with ASCII punctuation.

    Returns:
        The compiled pattern.
    """
    words = []
    for word in phrase.split():
        escaped = re.escape(word)
        escaped = re.sub(r"\\?-", _HYPHEN, escaped)
        escaped = re.sub(r"\\?'", _APOSTROPHE, escaped)
        words.append(escaped)
    return re.compile(_GAP.join(words))


def the_readings_applied(note: Dict[str, Any], readings: Tuple[Tuple[str, str, str], ...],
                         tally: Counter) -> int:
    """Rewrite each hand-read passage of one note.

    Args:
        note: The note's own fields, corrected in place.
        readings: The `(field, written, instead)` triples for this record.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many passages changed.
    """
    changed = 0
    for field, written, instead in readings:
        text = note.get(field)
        if not isinstance(text, str):
            continue
        settled = however_it_is_written(written).sub(instead.replace("\\", "\\\\"), text)
        if settled != text:
            note[field] = settled
            tally["a passage describing a body the record does not hold"] += 1
            changed += 1
    return changed


def the_orders_applied(event: Dict[str, Any], orders: Tuple[Tuple[str, float, str, Optional[str]], ...],
                       tally: Counter) -> int:
    """Put each order on the adult dose its own prose now states.

    Args:
        event: One EMR event, corrected in place.
        orders: The `(drug, dosage, unit, frequency)` tuples for this record.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many orders changed.
    """
    changed = 0
    for drug, dosage, unit, frequency in orders:
        for order in event.get("medications") or ():
            if drug.lower() not in (order.get("drug_name") or "").lower():
                continue
            wanted = {"dosage": dosage, "dosage_unit": unit}
            if frequency:
                wanted["frequency"] = frequency
            if all(order.get(field) == value for field, value in wanted.items()):
                continue
            order.update(wanted)
            tally["a dose computed from a child's weight"] += 1
            changed += 1
    return changed


def the_vitals_applied(event: Dict[str, Any], measures: Dict[str, Any], tally: Counter) -> int:
    """Put the event's vitals on the figures an adult body gives.

    Args:
        event: One EMR event, corrected in place.
        measures: The vitals to set, a `None` value removing the measurement.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many vitals changed.
    """
    vitals = event.get("vitals") or {}
    changed = 0
    for measure, value in measures.items():
        if vitals.get(measure) == value:
            continue
        vitals[measure] = value
        tally["a vital sign only a small child produces"] += 1
        changed += 1
    return changed


def the_records_settled(emr: Dict[str, Any], tally: Counter) -> int:
    """Rewrite every record this pass holds a reading for.

    Args:
        emr: One cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many fields changed.
    """
    changed = 0
    for mrn in THE_RECORDS_REWRITTEN:
        # Every visit, not only the first. These records were all single-visit until PT001095
        # arrived with the paediatric bolus on its second, where a pass reading `events[0]` left
        # it untouched and reported nothing. Each row's words are distinctive, so a row that
        # belongs to one visit finds only that one.
        for event in emr.get(mrn) or ():
            note = (event.get("note") or {}).get("note") or {}
            changed += the_readings_applied(note, AS_THE_RECORD_SHOULD_READ[mrn], tally)
            changed += the_orders_applied(event, AS_THE_ADULT_IS_PRESCRIBED.get(mrn, ()), tally)
            changed += the_vitals_applied(event, AS_THE_ADULT_BODY_MEASURES.get(mrn, {}), tally)
    return changed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    if the_records_settled(emr, tally) and not dry_run:
        write(path, emr)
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
