"""Let a child's alkaline phosphatase be read against a child's band.

Bone is growing in a child, and growing bone makes alkaline phosphatase: a child's normal runs to
350 U/L and an adolescent's to 150, where an adult's stops at 120. Forty-six alkaline phosphatases of
children under sixteen, in 35 visits, are printed against an adult's band -- `30-120 U/L` for most,
`44-147`, `30-130`, `45-115`, `45-120` and `45-150` for the rest -- and fourteen of them are flagged high on it:
PT000208's five-year-old reads 300 against 30-120, PT000292's five-year-old 250, PT000181's ten-year-old 150
and 130, PT000425's eleven-year-old 150 and 130, PT000001's eleven-year-old 150, PT000030's twelve-year-old 140.
Eleven of those sit inside the band the corpus itself prints for a child of that age elsewhere (`150-350` for a
toddler, `100-350` for an eight-year-old, `50-150` for a twelve-year-old).

So a child's alkaline phosphatase against an adult's band is judged against the band of their age:
`100-350 U/L` under ten, the widest the corpus prints for those ages, and `50-150 U/L` from ten to
fifteen. The flag is read again. Eleven flags fall, three stay high (a 680 in a fifteen-year-old and in
a three-year-old is high against any band) and none rise: the 32 results that were already normal stay normal,
because the child's band holds the figures they have. A figure already printed against a paediatric
band, which is any band that ends at 300 or more, is not touched.

Usage:
    python src/sampling/let_a_childs_alkaline_phosphatase_be_read_against_a_childs_band.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.lab_values import BAND, outside_range
from sampling.correct_each_record import correct_each_record, tallied
from sampling.let_an_adults_result_be_judged_against_an_adults_band import the_age_at

THE_OLDEST_CHILD = 16.0
THE_AGE_A_CHILDS_BAND_ENDS_AT = 10.0
A_CHILDS_BAND_UNDER_TWELVE = "100-350 U/L"
AN_ADOLESCENTS_BAND = "50-150 U/L"
# An adult's band stops here; a child's band goes past it.
THE_CEILING_OF_AN_ADULTS_BAND = 150.0
AN_ALKALINE_PHOSPHATASE = re.compile(r"^(?:alkaline phosphatase|alp)$", re.I)
A_UNIT_OF_ENZYME_ACTIVITY = re.compile(r"U/L$")


def it_is_an_adults_band(reference: str) -> bool:
    """Whether a reference range is an adult's band for alkaline phosphatase.

    Args:
        reference: The range as printed.

    Returns:
        `True` for a band whose ceiling is no higher than 150 and which starts at 30 to 45.
    """
    found = BAND.match(reference)
    if not found or not A_UNIT_OF_ENZYME_ACTIVITY.search(reference.strip()):
        return False
    low, high = float(found.group(1)), float(found.group(2))
    return 30.0 <= low <= 45.0 and high <= THE_CEILING_OF_AN_ADULTS_BAND


def the_childs_band(age: float) -> str:
    """The band a child's alkaline phosphatase is read against.

    Args:
        age: The child's age in years.

    Returns:
        The band, in U/L.
    """
    return A_CHILDS_BAND_UNDER_TWELVE if age < THE_AGE_A_CHILDS_BAND_ENDS_AT else AN_ADOLESCENTS_BAND


def the_visit_settled(patient: Dict[str, Any], visit: Dict[str, Any]) -> int:
    """Read a child's alkaline phosphatases against the band of their age, in place.

    Args:
        patient: The patient, read for the age on the day.
        visit: One visit, corrected in place.

    Returns:
        How many results changed band.
    """
    age = the_age_at(patient, visit)
    if age >= THE_OLDEST_CHILD:
        return 0
    changed = 0
    for panel in visit.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            if not AN_ALKALINE_PHOSPHATASE.match(str(metric.get("name")).strip()) \
                    or not it_is_an_adults_band(str(metric.get("reference_range"))):
                continue
            metric["reference_range"] = the_childs_band(age)
            metric["is_abnormal"] = outside_range(metric["observed_value"], metric["reference_range"])
            changed += 1
    return changed


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Settle the alkaline phosphatases of one record.

    Args:
        patient: The patient.
        visits: The patient's visits, corrected in place.

    Returns:
        How many results changed band.
    """
    return tallied({"alkaline phosphatases read against a child's band":
                    sum(the_visit_settled(patient, visit) for visit in visits)})


def main() -> None:
    """Let a child's alkaline phosphatase be read against a child's band."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
