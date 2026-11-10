"""
Counts ten CURB-65 scores off the chart they were written on, and names a language somebody speaks.

CURB-65 gives a point each for confusion, a urea above 7 mmol/L, a respiratory rate of 30 or more,
a systolic below 90 or a diastolic of 60 or less, and an age of 65 or over. Thirty-nine notes in
this corpus state a score. Ten of them cannot be counted from the chart they are written on, and
in each case the note's own bracket names the criterion that is wrong:

    PT000276    a score of 3 in a man of 75 with a urea of 21.3, justified as "age >=65, urea
                21.3 mmol/L and RR > 20" -- but the criterion is a rate of 30 or more and his is
                24, so the third point does not exist. At 2 he is the intermediate-risk patient
                the visit already treats: seen in clinic, oral antibiotic, reviewed at 48 hours.
    PT000304    a 2 read as "confusion, respiratory rate >=30, urea <7 mmol/L" at a rate of 29,
    PT001341    a 3 read as "confusion, urea 6.1 mmol/L, RR 29" where neither figure scores,
    PT000229    a 1 attributed to "RR >= 30" at a rate of 29, in a patient whose own note records
                the confusion that is the point he does score.
    EV000050    a 2 whose bracket lists one positive criterion and four negatives,
    EV000188    a 2 whose bracket lists five negatives,
    PT000056    a 1 whose bracket lists five negatives,
    EV000181    the same,
    EV000165    the same,
    PT000192    a 1 attributed to "RR > 30 /min" at a rate of 24.

The four whose score falls to 0 or 1 while the patient was admitted keep the admission: every one
of them has a saturation of 85 to 89 per cent on room air, and hypoxia admits a pneumonia whatever
the score says. That is what their notes already say beside the bracket; the score stops being the
reason given for it.

The twenty-nine others are left. A score of 2 on an age and a urea, or of 1 on a confusion, is
what the chart shows, and nine notes state no number at all.

And four Glasgow Coma Scales that do not read. A hundred and four of the 108 scales in this corpus
state a score between 3 and 15 over a maximum of 15. Two write the maximum wrong while printing
the components that prove the score -- "GCS 8/22 (E2 V2 M4)" and "GCS 8/16 (Eye 2, Verbal 2, Motor
4)", each summing to the 8 they state -- so the denominator is the figure that moves. The other two
are EV000111's "GCS 21/15" at two visits, which is no score at all; its own planned summary says
11 at both, and so do the nine other records the same severe-malaria sentence is written on.

And a language nobody speaks. Eight passages across two records offer written information,
education and instructions "in Ethiopian". There is no Ethiopian language: both patients are
ethnic Somalis from the Somali Region whose header records Somali, which is what a leaflet would
be printed in. The other four notes naming a nationality -- Nigerian Pidgin, Cameroonian Pidgin --
are naming real languages and are left.

Usage:
    python src/sampling/let_a_score_count_what_the_chart_shows.py [--dry-run]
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

# The characters this corpus writes inside a score's own bracket.
A_NON_BREAKING_HYPHEN = chr(0x2011)
BESIDE_A_FIGURE = chr(0x202F)
AT_LEAST = chr(0x2265)
CURB = f"CURB{A_NON_BREAKING_HYPHEN}65"

# What each criterion of the score asks of the chart.
A_UREA_ABOVE = 7.0
A_RATE_OF_AT_LEAST = 30.0
A_SYSTOLIC_BELOW = 90.0
A_DIASTOLIC_OF_AT_MOST = 60.0
FROM_THE_AGE_OF = 65.0
A_STATED_SCORE = re.compile(rf"{CURB}[^.]{{0,30}}?(?:score|{BESIDE_A_FIGURE}?=)"
                            rf"[^.\d]{{0,12}}(\d)")

# A score the chart cannot count, and what it reads once it is counted: the visit, the field, the
# bracket as written and the bracket the chart supports.
AS_THE_SCORE_READS: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "PT000276": ((21, "assessment",
                  f"{CURB} score 3: age {AT_LEAST}65, urea 21.3{BESIDE_A_FIGURE}mmol/L and "
                  f"RR{BESIDE_A_FIGURE}>{BESIDE_A_FIGURE}20)",
                  f"{CURB} score 2: age {AT_LEAST}65 and urea 21.3{BESIDE_A_FIGURE}mmol/L)"),),
    "PT000056": ((20, "assessment",
                  f"{CURB} score 1 – age <65,", f"{CURB} score 0 – age <65,"),),
    "PT000192": ((25, "assessment",
                  f"{CURB} score 1 (RR{BESIDE_A_FIGURE}>{BESIDE_A_FIGURE}30{BESIDE_A_FIGURE}/min)",
                  f"{CURB} score 0 (respiratory rate 24{BESIDE_A_FIGURE}/min, no criterion met)"),),
    "PT000229": ((5, "assessment",
                  f"{CURB} score is 1 (RR{BESIDE_A_FIGURE}{AT_LEAST}{BESIDE_A_FIGURE}30), but "
                  f"hypoxia (SpO2{BESIDE_A_FIGURE}<{BESIDE_A_FIGURE}90% on room air) and "
                  f"confusion warrant admission",
                  f"{CURB} score is 1 (confusion), and hypoxia "
                  f"(SpO2{BESIDE_A_FIGURE}<{BESIDE_A_FIGURE}90% on room air) warrants admission"),),
    "PT000304": ((2, "assessment",
                  f"{CURB} score of 2 (confusion, respiratory rate {AT_LEAST}30, "
                  f"urea <7{BESIDE_A_FIGURE}mmol/L) warrants inpatient management",
                  f"{CURB} score of 1 (confusion, with a respiratory rate of 29 and a urea of "
                  f"6.2{BESIDE_A_FIGURE}mmol/L below the thresholds); the hypoxia warrants "
                  f"inpatient management"),),
    "PT001341": ((1, "assessment",
                  f"{CURB} score = 3 (confusion, urea 6.1 mmol/L, RR 29) indicating need for "
                  f"inpatient management",
                  f"{CURB} score = 1 (confusion, with urea 6.1 mmol/L and RR 29 below the "
                  f"thresholds); the hypoxia indicates need for inpatient management"),),
    "EV000050": ((13, "assessment",
                  f"{CURB}{BESIDE_A_FIGURE}={BESIDE_A_FIGURE}2 (confusion absent, urea not "
                  f"measured, RR{BESIDE_A_FIGURE}>{BESIDE_A_FIGURE}30 on admission, "
                  f"BP{BESIDE_A_FIGURE}>{BESIDE_A_FIGURE}90/60, age{BESIDE_A_FIGURE}<"
                  f"{BESIDE_A_FIGURE}65)",
                  f"{CURB}{BESIDE_A_FIGURE}={BESIDE_A_FIGURE}1 (respiratory rate 30 on admission; "
                  f"confusion absent, urea not measured, BP{BESIDE_A_FIGURE}>{BESIDE_A_FIGURE}"
                  f"90/60, age{BESIDE_A_FIGURE}<{BESIDE_A_FIGURE}65)"),),
    "EV000165": ((3, "assessment",
                  f"{CURB} score is 1 (age <65,", f"{CURB} score is 0 (age <65,"),),
    "EV000181": ((23, "assessment",
                  f"{CURB} score 1 – age <65,", f"{CURB} score 0 – age <65,"),),
    "EV000188": ((1, "assessment",
                  f"{CURB} score 2 (confusion{A_NON_BREAKING_HYPHEN}no, "
                  f"urea{A_NON_BREAKING_HYPHEN}not measured, RR{BESIDE_A_FIGURE}29, "
                  f"BP{BESIDE_A_FIGURE}126/83, age{BESIDE_A_FIGURE}<{BESIDE_A_FIGURE}65) "
                  f"justified inpatient care",
                  f"{CURB} score 0 (confusion{A_NON_BREAKING_HYPHEN}no, "
                  f"urea{A_NON_BREAKING_HYPHEN}not measured, RR{BESIDE_A_FIGURE}29, "
                  f"BP{BESIDE_A_FIGURE}126/83, age{BESIDE_A_FIGURE}<{BESIDE_A_FIGURE}65), and "
                  f"the hypoxia justified inpatient care"),),
}

# A nationality offered as a language, and the language the patient's header records.
# A Glasgow Coma Scale written over a maximum that is not fifteen, or over a score no scale
# reaches. 104 of the 108 scales in this corpus read correctly, and these four do not. PT001095
# and PT001207 each print the three components beside the total -- "(E2 V2 M4)", "(Eye 2, Verbal
# 2, Motor 4)" -- which sum to the 8 they state, so the score is right and only the maximum is
# wrong. EV000111's 21 is no score at all, and its own `encounter_summary` says 11 at both visits,
# as do the nine other records this severe-malaria passage is written on.
AS_THE_SCALE_IS_WRITTEN: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "PT001095": ((1, "objective", "GCS 8/22", "GCS 8/15"),),
    "PT001207": ((1, "objective", "GCS 8/16", "GCS 8/15"),),
    "EV000111": ((2, "daily_notes", "GCS 21/15", "GCS 11/15"),
                 (3, "objective", "GCS 21/15", "GCS 11/15")),
}

AS_THE_LANGUAGE_READS: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "PT000276": ((1, "subjective", "questions in Ethiopian", "questions in Somali"),
                 (1, "plan", "information in Ethiopian", "information in Somali"),
                 (10, "plan", "education in Ethiopian", "education in Somali"),
                 (21, "subjective", "speaks Ethiopian", "speaks Somali"),
                 (21, "plan", "instructions in Ethiopian", "instructions in Somali")),
    "PT000301": ((1, "plan", "chart in Ethiopian", "chart in Somali"),
                 (8, "plan", "leaflet in Ethiopian", "leaflet in Somali"),
                 (9, "plan", "material in Ethiopian/Ethiopian language",
                  "material in Somali")),
}


def the_urea_in(encounter: Dict[str, Any]) -> Optional[float]:
    """The urea this visit measured, or `None` where it measured none.

    Args:
        encounter: The visit.

    Returns:
        The figure in millimoles per litre.
    """
    for panel in encounter.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            if "urea" in str(metric.get("name") or "").lower():
                try:
                    return float(str(metric.get("observed_value")).split()[0])
                except (TypeError, ValueError):
                    return None
    return None


def the_score_the_chart_shows(age: float, encounter: Dict[str, Any]) -> int:
    """How much of a CURB-65 score this visit's own measurements account for.

    Confusion is the one criterion a chart does not hold as a figure, so it is left out: a stated
    score is read against this as the floor it cannot go below and this plus one as the ceiling.

    Args:
        age: How old the patient was at the visit.
        encounter: The visit.

    Returns:
        The points the chart supplies, out of the four it can.
    """
    vitals = encounter.get("vitals") or {}
    urea = the_urea_in(encounter)
    systolic, _, diastolic = str(vitals.get("BP") or "0/0").partition("/")
    return sum((age >= FROM_THE_AGE_OF,
                urea is not None and urea > A_UREA_ABOVE,
                float(vitals.get("RR") or 0) >= A_RATE_OF_AT_LEAST,
                float(systolic or 0) < A_SYSTOLIC_BELOW
                or float(diastolic or 0) <= A_DIASTOLIC_OF_AT_MOST))


def the_stated_score(encounter: Dict[str, Any]) -> Optional[int]:
    """The score one visit's own prose states, or `None` where it states no number.

    Args:
        encounter: The visit.

    Returns:
        The number.
    """
    written = " ".join(str(value) for value
                       in ((encounter.get("note") or {}).get("note") or {}).values()
                       if isinstance(value, str))
    said = A_STATED_SCORE.search(written)
    return int(said.group(1)) if said else None


def _the_visit(encounters: Any, event_index: int) -> Optional[Dict[str, Any]]:
    """One patient's visit by its event index, or `None` where they do not hold it."""
    for visit in encounters or []:
        if visit["metadata"]["event_index"] == event_index:
            return visit
    return None


def the_passages_corrected(record: Tuple[str, Any], tally: Counter) -> int:
    """Count one patient's scores off their chart and name the language they speak, in place.

    Args:
        record: The patient's medical record number and their visits.
        tally: What was corrected, updated in place.

    Returns:
        How many passages were corrected.
    """
    mrn, encounters = record
    corrected = 0
    for table, what in ((AS_THE_SCORE_READS, "a score counted off the chart it is written on"),
                        (AS_THE_SCALE_IS_WRITTEN, "a scale written over its own maximum"),
                        (AS_THE_LANGUAGE_READS, "a nationality offered as a language")):
        for event_index, field, was, instead in table.get(mrn, ()):
            written = ((_the_visit(encounters, event_index) or {}).get("note") or {}).get("note") or {}
            if was not in str(written.get(field) or ""):
                continue
            written[field] = str(written[field]).replace(was, instead)
            tally[what] += 1
            corrected += 1
    return corrected


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort's scores and languages.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    _, emr_file = COHORT_FILES[cohort]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    corrected = sum(the_passages_corrected(record, tally) for record in emr.items())
    if corrected and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Let every score count what the chart shows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
