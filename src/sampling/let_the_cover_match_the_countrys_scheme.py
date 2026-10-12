"""
Stops a record leaving a patient uninsured whom their country's scheme insures.

Whether a patient carries health insurance is not a free variable: it is decided by the scheme
their country runs. Across this corpus it was set at around two in five everywhere, from Rwanda to
Niger, which is true of neither.

Rwanda runs the Mutuelle de Sante, the community-based scheme that covers the large majority of the
population, with the poorest households' premiums paid for them out of the national budget. Ninety-
nine Rwandan patients were here and sixty-seven of them carried no cover, which inverts the one
country in the region where cover is close to universal -- and several of those sixty-seven had
intensive care, dialysis and cross-sectional imaging in their notes, which somebody had to pay for.

Ghana runs the National Health Insurance Scheme, which does not merely offer cover to children,
people over seventy and pregnant women: it exempts them from the premium and enrols them. Four
patients over seventy and a number of children and pregnant women were recorded as uninsured, which
the scheme's own rules do not allow.

Morocco extended Assurance Maladie Obligatoire to the self-employed and then, through AMO-Tadamon,
to households that had been covered by the old medical-assistance scheme, which took cover close to
the whole population.

So cover follows the scheme. Where the scheme exempts the patient outright, they are insured. Where
the scheme is near-universal, they are insured if their record holds care that had to be paid for --
which both corrects the cover and settles how the care was afforded. A patient in a near-universal
scheme whose record holds nothing costly keeps what they had, because nothing in the record argues
either way and the genuinely unenrolled minority belongs here too.

Nothing is taken away from anybody. Cover is only too high in the countries whose schemes reach a
small minority -- Nigeria, Uganda, Tanzania, Cameroon and the Sahel -- and taking it from a patient
whose notes record a CT scan would create the contradiction this pass exists to remove.

Usage:
    python src/sampling/let_the_cover_match_the_countrys_scheme.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}


class WhoTheSchemeCovers(NamedTuple):
    """One country's health-insurance scheme, as far as who it covers.

    Attributes:
        scheme: What the scheme is called.
        nearly_everybody: Whether the scheme reaches close to the whole population.
        exempt_under: Children below this age pay no premium and are enrolled.
        exempt_over: People above this age pay no premium and are enrolled.
        exempts_pregnancy: Whether pregnancy itself carries the exemption.
    """

    scheme: str
    nearly_everybody: bool = False
    exempt_under: Optional[float] = None
    exempt_over: Optional[float] = None
    exempts_pregnancy: bool = False


# Only the schemes that settle a patient's cover by themselves are listed. A country whose scheme
# reaches a minority decides nothing about any one patient, so it is absent and its patients are
# left as they are.
THE_SCHEME_OF: Dict[str, WhoTheSchemeCovers] = {
    "Rwandan": WhoTheSchemeCovers("Mutuelle de Sante", nearly_everybody=True),
    "Moroccan": WhoTheSchemeCovers("Assurance Maladie Obligatoire", nearly_everybody=True),
    "Ghanaian": WhoTheSchemeCovers("National Health Insurance Scheme", exempt_under=18.0,
                                   exempt_over=70.0, exempts_pregnancy=True),
}
# Care nobody pays for out of pocket in these countries, so a record holding it says somebody was
# covered: a bed on a unit, a machine, a scanner, a theatre, a transfusion, a cancer drug.
CARE_SOMEBODY_PAID_FOR = re.compile(
    r"intensive care|\bICU\b|high[- ]dependency|h(?:a)?emodialysis|\bdialysis\b|"
    r"\bCT\b|computed tomograph|\bMRI\b|magnetic resonance|echocardiogra|endoscop|colonoscop|"
    r"mechanical ventilat|intubat|laparotom|craniotom|arthroplast|"
    r"chemotherap|radiotherap|packed red (?:blood )?cells|fresh frozen plasma|"
    r"cardiac cath|angiograph|angioplast", re.I)
# What a pregnancy field says when there is one.
A_PREGNANCY_UNDER_WAY = re.compile(r"pregnan|antenatal|gravid|trimester", re.I)
NOT_PREGNANT = re.compile(r"not applicable|not pregnant|none", re.I)


def is_pregnant(pregnancy_status: str) -> bool:
    """Whether a patient's record says a pregnancy is under way.

    Args:
        pregnancy_status: The field as the record holds it.

    Returns:
        `True` if the record says she is pregnant.
    """
    if not pregnancy_status or NOT_PREGNANT.search(pregnancy_status):
        return False
    return bool(A_PREGNANCY_UNDER_WAY.search(pregnancy_status))


def exempted_from_the_premium(scheme: WhoTheSchemeCovers, age: Optional[float],
                              pregnancy_status: str) -> bool:
    """Whether the scheme exempts this patient from its premium and so enrols them.

    Args:
        scheme: The country's scheme.
        age: The patient's age in years.
        pregnancy_status: The patient's pregnancy field.

    Returns:
        `True` if the scheme's own rules cover them whatever else is true.
    """
    if scheme.exempts_pregnancy and is_pregnant(pregnancy_status):
        return True
    if age is None:
        return False
    if scheme.exempt_under is not None and age < scheme.exempt_under:
        return True
    return scheme.exempt_over is not None and age > scheme.exempt_over


def holds_care_somebody_paid_for(encounters: Any) -> bool:
    """Whether a record holds care that had to be paid for.

    Args:
        encounters: The patient's visits.

    Returns:
        `True` if any visit records a unit bed, a machine, a scanner, a theatre or a transfusion.
    """
    for encounter in encounters or []:
        setting = str((encounter.get("metadata") or {}).get("setting") or "")
        if CARE_SOMEBODY_PAID_FOR.search(setting):
            return True
        for order in encounter.get("medications") or []:
            if CARE_SOMEBODY_PAID_FOR.search(str(order.get("drug_name") or "")):
                return True
        for written in ((encounter.get("note") or {}).get("note") or {}).values():
            if isinstance(written, str) and CARE_SOMEBODY_PAID_FOR.search(written):
                return True
    return False


def the_scheme_covers(patient: Dict[str, Any], encounters: Any) -> Tuple[bool, str]:
    """Whether the patient's country's scheme settles that they are covered.

    Args:
        patient: The patient's record.
        encounters: The patient's visits.

    Returns:
        Whether the scheme covers them, and why -- an empty reason if the scheme settles nothing.
    """
    scheme = THE_SCHEME_OF.get(str(patient.get("nationality") or ""))
    if scheme is None:
        return False, ""
    age = patient.get("age") and float(patient["age"])
    if exempted_from_the_premium(scheme, age, str(patient.get("pregnancy_status") or "")):
        return True, f"{scheme.scheme} exempts them from the premium"
    if scheme.nearly_everybody and holds_care_somebody_paid_for(encounters):
        return True, f"{scheme.scheme} covers nearly everybody, and the care was paid for"
    return False, ""


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Lets one cohort's cover follow the scheme of each patient's country.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    why: Counter = Counter()
    insured = []
    for patient in patients:
        if patient.get("has_insurance"):
            continue
        covered, reason = the_scheme_covers(patient, emr.get(patient["mrn_no"]))
        if covered:
            patient["has_insurance"] = True
            why[f"{patient.get('nationality')}: {reason}"] += 1
            insured.append(patient["mrn_no"])
    if insured and not dry_run:
        write(DATA_DIR / patient_file, patients)
    still_uninsured = Counter(str(p.get("nationality")) for p in patients
                              if not p.get("has_insurance")
                              and str(p.get("nationality")) in THE_SCHEME_OF)
    return {"insured": len(insured), "why": why.most_common(),
            "left_uninsured_under_a_listed_scheme": dict(still_uninsured)}


def main() -> None:
    """Let every patient's cover follow the scheme their country runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
