"""
Settles one record's bipolar treatment into a single course, and takes lithium out of a failing
kidney.

PT000494's eighteen psychiatric visits alternate between two prescriptions with nothing between
them. Nine read "quetiapine 300 mg once daily and lamotrigine 25 mg once daily"; four read
"lithium carbonate 300 mg twice daily and quetiapine 50 mg nightly"; and over the last eight
months they take turns -- lithium at eight months, lamotrigine at seven and six, lithium at three,
lamotrigine at seven weeks, lithium at one month. No course of treatment looks like that.

Her record contains the two moments that explain a change, and uses neither. Fifteen months ago
she swings into depression for the first time, which is where lamotrigine belongs and where her
quetiapine goes from 50 mg to 300 mg. Ten months ago the renal clinic finds a filtration of 34,
and lithium is not given below 45 when anything else will do -- she is already taking two drugs
that work for her. So lithium runs from the mania of four years ago to that renal clinic and stops
there, and quetiapine with lamotrigine runs from the depression onwards.

The most dangerous line in the record is the one that keeps it: the visit eight months ago reads
"renal function (creatinine 2.1 mg/dL, eGFR 27 mL/min/1.73m2) ... within safe ranges for continued
lithium use", which is a filtration a third of the threshold, and the visit a month ago reports
"renal function ... within normal limits" beside a creatinine of 1.9. Both now say what the figure
says.

One smaller thing goes with it. Every visit for fifteen months promises to titrate the lamotrigine
"to 200 mg over 6 weeks" and every visit still orders 25 mg, which is a quarter of the dose that
treats anything. The titration happens: 25 mg at the start, 100 mg a month later, 200 mg from
there on, and the visits after it stop promising a titration that is already done.

Usage:
    python src/sampling/let_the_mood_regimen_follow_one_course.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_record_name_the_patient_it_belongs_to import every_string_about_the_patient

DATA_DIR = ROOT / "data"
EMR_FILE = "emr.json"
WHOSE_RECORD = "PT000494"

_GAP = r"[\s  ]*"
_SPACE = r"[\s  ]+"

THE_DEPRESSION_BEGINS = 8
THE_KIDNEY_RULES_OUT_LITHIUM_FROM = 14
A_MOOD_STABILISER = "lithium"

# How much lamotrigine each visit of the titration carries, and the maintenance dose from the end
# of it onwards.
WHILE_THE_LAMOTRIGINE_TITRATES = {8: "25", 10: "100"}
THE_LAMOTRIGINE_MAINTENANCE_DOSE = "200"
# Lithium runs alongside the new pair until the kidney stops it, so the visits between the
# depression and the renal clinic order it too.
A_LITHIUM_ORDER = {"drug_name": "Lithium carbonate", "dosage": 300.0, "dosage_unit": "mg",
                   "route": "oral", "frequency": "twice daily", "duration": "indefinite",
                   "adherence_status_verified": True}
THE_PAIR_SHE_TOLERATES = (
    {"drug_name": "quetiapine", "dosage": 300.0, "dosage_unit": "mg", "route": "oral",
     "frequency": "once daily", "duration": "indefinite",
     "adherence_status_verified": True},
    {"drug_name": "lamotrigine", "dosage": None, "dosage_unit": "mg", "route": "oral",
     "frequency": "once daily", "duration": "indefinite", "adherence_status_verified": True},
)
A_PSYCHIATRIC_DRUG = re.compile(r"lithium|quetiapine|lamotrigine", re.I)
# The visits whose linked condition is her bipolar disorder and which therefore carry the regimen.
# Her other visits order what they are for and nothing else, which is how this record is written.
A_MOOD_VISIT = "Bipolar Disorder"


def how_much_lamotrigine(index: int) -> str:
    """The lamotrigine dose one visit of the course carries.

    Args:
        index: The visit's event index.

    Returns:
        The dose in milligrams, as the orders write it.
    """
    return WHILE_THE_LAMOTRIGINE_TITRATES.get(index, THE_LAMOTRIGINE_MAINTENANCE_DOSE)


def the_regimen_for(index: int) -> Tuple[Dict[str, Any], ...]:
    """What one mood visit should order.

    Args:
        index: The visit's event index.

    Returns:
        The orders, written the way her other orders are.
    """
    pair = tuple({**agent, "dosage": (float(how_much_lamotrigine(index))
                                      if agent["dosage"] is None else agent["dosage"])}
                 for agent in THE_PAIR_SHE_TOLERATES)
    return (pair if index >= THE_KIDNEY_RULES_OUT_LITHIUM_FROM
            else (dict(A_LITHIUM_ORDER),) + pair)


# The promise of a titration, in each of the seven ways these notes write it, so that the visits
# after the titration is finished stop making it.
A_TITRATION_STILL_PROMISED: Tuple[str, ...] = (
    rf",{_GAP}with planned titration to 200{_GAP}mg over 6{_GAP}weeks as per mood stabiliser "
    rf"protocol",
    rf",{_GAP}with planned titration to 200{_GAP}mg over 6{_GAP}weeks as tolerated",
    rf",{_GAP}with planned slow titration to 200{_GAP}mg over 6{_GAP}weeks",
    rf",{_GAP}with the planned slow titration to the target dose already underway",
    rf"{_GAP}\(titrating to 200{_GAP}mg over 6{_GAP}weeks\)",
    rf"{_GAP}\(titrated slowly to target 200{_GAP}mg over 6{_GAP}weeks\)",
    rf"{_GAP}\(titrated slowly to 200{_GAP}mg over 6{_GAP}weeks\)",
    rf",{_GAP}titrated slowly to 200{_GAP}mg over 6{_GAP}weeks",
    rf"{_GAP}with planned titration to 200{_GAP}mg over 6{_GAP}weeks",
)
# The parenthesis that recounts a four-day uptitration at every visit for over a year.
A_QUETIAPINE_START_RECOUNTED: Tuple[Tuple[str, str], ...] = (
    (rf"{_GAP}\(titrated from 50{_GAP}mg over 4{_GAP}days,{_GAP}long{_GAP}[‐-―-]?"
     rf"{_GAP}term\)", " long-term"),
    (rf",{_GAP}titrated from 50{_GAP}mg over 4{_GAP}days,{_GAP}long{_GAP}[‐-―-]?"
     rf"{_GAP}term", ", long-term"),
    (rf"{_GAP}\(titrated from 50{_GAP}mg over 4{_GAP}days\)", ""),
)

# Lines no dose substitution can reach, by event index.
AS_THE_VISIT_SHOULD_READ: Dict[int, Tuple[Tuple[str, str], ...]] = {
    8: ((rf"Continue lamotrigine 25{_GAP}mg oral once daily with planned titration to 200{_GAP}mg "
         rf"over 6{_GAP}weeks\.",
         "Start lamotrigine 25 mg oral once daily, to be titrated to 200 mg over six weeks, and "
         "continue lithium carbonate 300 mg twice daily for now."),),
    10: ((rf"We will maintain quetiapine 300{_GAP}mg once daily and lamotrigine 100{_GAP}mg once "
          rf"daily",
          "We will maintain quetiapine 300 mg once daily, raise lamotrigine to 100 mg once daily "
          "as the fourth step of its titration, and continue lithium carbonate 300 mg twice "
          "daily"),),
    14: ((rf"3\.{_GAP}Blood pre",
          "3. Psychiatry: her lithium is stopped today, because a filtration of 34 is below the "
          "level at which it can safely be continued and she is already stable on quetiapine and "
          "lamotrigine, which the kidney does not clear. Renal function to be repeated in four "
          "weeks. 4. Blood pre"),),
    16: ((rf"Bipolar disorder, type I, currently stable on lithium therapy with no evidence of an "
          rf"acute mood episode\.",
          "Bipolar disorder, type I, currently stable on quetiapine and lamotrigine with no "
          "evidence of an acute mood episode, two months after her lithium was stopped for her "
          "kidney disease."),
         (rf"Renal function \(creatinine 2\.1{_GAP}mg/dL, eGFR 27{_GAP}mL/min/1\.73m²\) and "
          rf"thyroid function \(TSH 2\.1{_GAP}mIU/L\) are within safe ranges for continued "
          rf"lithium use\.",
          "Renal function remains impaired (creatinine 2.1 mg/dL, eGFR 27 mL/min/1.73m2, "
          "stage 4), which is why her lithium was stopped; thyroid function (TSH 2.1 mIU/L) is "
          "normal."),
         (rf"Continue lithium carbonate 300{_GAP}mg PO twice daily\.",
          "Continue quetiapine 300 mg PO nightly and lamotrigine 200 mg PO once daily."),
         (rf"Review serum lithium level, renal function \(creatinine, eGFR\) and thyroid function "
          rf"\(TSH\) in three months; repeat these labs now to confirm stability\.",
          "Review renal function (creatinine, eGFR) in three months; repeat it now to confirm "
          "the stage."),
         (rf"Counsel patient and husband on the importance of medication adherence, adequate "
          rf"hydration and a low{_GAP}[‐-―-]?{_GAP}sodium diet while on lithium\.",
          "Counsel patient and husband on the importance of medication adherence, adequate "
          "hydration and a low-sodium diet for her kidney disease."),
         (rf"Maintain current quetiapine dose \(50{_GAP}mg PO nightly\) as the patient remains "
          rf"stable\.",
          "Refer to nephrology for joint review of her kidney disease and her medicines."),
         (rf"Educate on signs of lithium toxicity \(tremor, nausea, polyuria\) and advise seeking "
          rf"care promptly if they occur\.",
          "Educate on the signs of worsening kidney function (swelling, breathlessness, falling "
          "urine output) and advise seeking care promptly if they occur."),),
    22: ((rf"patient expresses distrust about recent dose adjustment despite therapeutic lithium "
          rf"level\.",
          "patient expresses distrust about the stopping of her lithium five months ago, although "
          "she has stayed well on the two drugs that replaced it."),
         (rf"Continue lithium carbonate 300{_GAP}mg PO BID; maintain current dose as serum level "
          rf"is therapeutic\.",
          "Continue quetiapine 300 mg PO nightly and lamotrigine 200 mg PO once daily; no dose "
          "change, as she is at maintenance on both."),
         (rf"Continue quetiapine 50{_GAP}mg PO nightly for mood stabilisation\.",
          "Reinforce that neither drug is cleared by the kidney, which is why they were chosen."),
         (rf"Order repeat lithium level and renal/thyroid/liver function tests in 4{_GAP}weeks to "
          rf"ensure continued safety\.",
          "Order repeat renal and liver function tests in 4 weeks to ensure continued safety."),),
    25: ((rf"She confirms regular intake of her lithium tablets, although she remains somewhat "
          rf"skeptical about the need for lifelong treatment\.",
          "She confirms regular intake of her quetiapine and lamotrigine, although she remains "
          "somewhat skeptical about the need for lifelong treatment."),
         (rf"who remains euthymic and clinically stable on lithium carbonate\.",
          "who remains euthymic and clinically stable on quetiapine and lamotrigine, nine months "
          "after her lithium was stopped for chronic kidney disease."),
         (rf"Serum lithium is within the therapeutic window and both renal function and thyroid "
          rf"function are within normal limits\.",
          "Thyroid function is normal, and her creatinine of 1.9 mg/dL is a little above the "
          "figure the renal clinic recorded nine months ago, so her kidney disease is "
          "progressing slowly as expected."),
         (rf"The plan is to continue lithium carbonate 300{_GAP}mg taken orally twice daily on an "
          rf"indefinite basis\.",
          "The plan is to continue quetiapine 300 mg nightly and lamotrigine 200 mg once daily on "
          "an indefinite basis."),
         (rf"Serum lithium, renal function tests and thyroid{_GAP}[‐-―-]?{_GAP}"
          rf"stimulating hormone will be repeated in three months",
          "Renal function tests and thyroid-stimulating hormone will be repeated in three "
          "months"),),
}
# The level her panels still report at visits where she is no longer taking the drug.
A_LITHIUM_LEVEL = re.compile(r"^\s*lithium\b", re.I)
# The reasons those visits still give for a renal or a thyroid panel. Both panels are still owed
# her -- the kidney because it is failing, the thyroid because lithium's effect on it outlasts the
# drug -- so only the reason changes.
AS_THE_PANEL_IS_STILL_OWED: Tuple[Tuple[str, str], ...] = (
    (r"Baseline renal function assessment to ensure safe lithium dosing",
     "Renal function assessment in her chronic kidney disease"),
    (rf"Routine thyroid monitoring due to long{_GAP}[\u2010-\u2015-]?{_GAP}term lithium therapy",
     "Routine thyroid monitoring after her years on lithium"),
    (r"baseline renal function monitoring given chronic kidney disease and lithium therapy",
     "renal function monitoring given chronic kidney disease"),
    (r"monitor thyroid function because lithium can affect thyroid status",
     "monitor thyroid function because her years on lithium can still affect it"),
    (r"Monitoring renal function due to chronic kidney disease and lithium therapy",
     "Monitoring renal function due to chronic kidney disease"),
    (rf"Screening for lithium{_GAP}[\u2010-\u2015-]?{_GAP}induced thyroid dysfunction",
     "Screening for thyroid dysfunction after her years on lithium"),
)


def the_doses_settled(encounter: Dict[str, Any]) -> int:
    """Put one visit's doses and promises onto the single course, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many pieces of prose changed.
    """
    index = encounter["metadata"]["event_index"]
    readings: List[Tuple[str, str]] = [
        (rf"lamotrigine 25{_GAP}mg", f"lamotrigine {how_much_lamotrigine(index)} mg")]
    if index > min(WHILE_THE_LAMOTRIGINE_TITRATES):
        readings.append((rf"lamotrigine 100{_GAP}mg", f"lamotrigine {how_much_lamotrigine(index)} mg"))
    if how_much_lamotrigine(index) == THE_LAMOTRIGINE_MAINTENANCE_DOSE:
        readings += [(promised, "") for promised in A_TITRATION_STILL_PROMISED]
        readings += list(A_QUETIAPINE_START_RECOUNTED)
    changed = 0
    for container, key, written in list(every_string_about_the_patient(encounter)):
        corrected = written
        for pattern, instead in readings:
            corrected = re.sub(pattern, instead, corrected)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def the_prose_settled(encounter: Dict[str, Any]) -> int:
    """Put one visit's lines about lithium onto what replaced it, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many pieces of prose changed.
    """
    readings = AS_THE_VISIT_SHOULD_READ.get(encounter["metadata"]["event_index"], ())
    changed = 0
    for container, key, written in list(every_string_about_the_patient(encounter)):
        corrected = written
        for pattern, instead in readings:
            corrected = re.sub(pattern, instead, corrected)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def the_orders_settled(encounter: Dict[str, Any]) -> int:
    """Put one mood visit's orders onto the single course, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many orders were replaced.
    """
    orders = encounter.get("medications") or []
    standing = [position for position, order in enumerate(orders)
                if A_PSYCHIATRIC_DRUG.search(str(order.get("drug_name") or ""))]
    regimen = the_regimen_for(encounter["metadata"]["event_index"])
    if not standing or [orders[position] for position in standing] == list(regimen):
        return 0
    for position in reversed(standing):
        orders.pop(position)
    orders[standing[0]:standing[0]] = [dict(order) for order in regimen]
    return len(standing)


def the_level_dropped(encounter: Dict[str, Any]) -> int:
    """Drop a serum lithium level from a visit at which she is no longer taking it, in place.

    Only a panel that is nothing but the level goes: the renal and thyroid panels ordered beside
    it are still owed her, and keep their metrics.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many panels were dropped.
    """
    panels = encounter.get("lab_results") or []
    dropped = [panel for panel in panels
               if all(A_LITHIUM_LEVEL.search(str(metric.get("name")))
                      for metric in panel.get("metrics") or [{}])]
    for panel in dropped:
        panels.remove(panel)
    return len(dropped)


def the_indication_settled(encounter: Dict[str, Any]) -> int:
    """Put a panel still requisitioned for lithium onto the reason it is owed, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many indications changed.
    """
    changed = 0
    for panel in encounter.get("lab_results") or []:
        written = str(panel.get("indication") or "")
        corrected = written
        for pattern, instead in AS_THE_PANEL_IS_STILL_OWED:
            corrected = re.sub(pattern, instead, corrected)
        if corrected != written:
            panel["indication"] = corrected
            changed += 1
    return changed


def the_course_settled(encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Settle one record's bipolar treatment into a single course, in place.

    Args:
        encounters: Her visits, corrected in place.

    Returns:
        A tally of what changed, by what it was.
    """
    counted: Dict[str, int] = {}

    def tally(what: str, how_many: int) -> None:
        if how_many:
            counted[what] = counted.get(what, 0) + how_many

    for encounter in encounters:
        index = encounter["metadata"]["event_index"]
        if index >= THE_DEPRESSION_BEGINS:
            tally("a dose or a promise of a titration that never happened",
                  the_doses_settled(encounter))
        tally("a line that could not be reached by a dose", the_prose_settled(encounter))
        if index < THE_DEPRESSION_BEGINS:
            continue
        if encounter["metadata"].get("linked_condition") == A_MOOD_VISIT:
            tally("an order now on the single course", the_orders_settled(encounter))
        if index >= THE_KIDNEY_RULES_OUT_LITHIUM_FROM:
            tally("a lithium level measured after it was stopped", the_level_dropped(encounter))
            tally("a panel still requisitioned for a drug she has stopped",
                  the_indication_settled(encounter))
    return counted


def _cohort(dry_run: bool) -> Dict[str, int]:
    """Let the one record whose mood regimen alternates follow a single course."""
    emr = json.loads((DATA_DIR / EMR_FILE).read_text(encoding="utf-8"))
    counted = the_course_settled(emr.get(WHOSE_RECORD) or [])
    if counted and not dry_run:
        write(DATA_DIR / EMR_FILE, emr)
    return counted


def main() -> None:
    """Let the mood regimen follow one course, and the kidney keep lithium out of it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({"train": _cohort(arguments.dry_run)}, indent=1))


if __name__ == "__main__":
    main()
