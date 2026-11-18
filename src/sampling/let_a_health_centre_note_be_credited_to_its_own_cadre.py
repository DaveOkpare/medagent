"""
Credits a health centre's notes to the clinician a health centre is staffed by.

Five thousand four hundred and seventy notes are authored at a Primary Health Centre, and the
corpus staffs one as the systems it models do: two thousand nine hundred and twenty-five general
practitioners, one thousand two hundred and ninety-five general clinical officers, four hundred and
eleven staff nurses. Six hundred and thirty-five are authored by a doctor holding a hospital
specialty -- a hundred and fifty internists, seventy-seven dermatologists, sixty-seven
paediatricians, sixty infectious disease physicians, forty-two psychiatrists.

Whether that is wrong is decided by the note rather than by the tier, because a specialist does
visit a health centre. four hundred and seventeen never name the specialty anywhere
in their own prose: the history, the examination and the orders are a general consultation and the
specialty is a label on top of it. A hundred and forty-seven do name it, and read again a hundred and thirty-eight of those name it as
something said about someone else: a referral ("nephrology referral if eGFR falls"), a follow-up
due ("follow-up in the neurology clinic in 4 weeks"), an earlier review ("since his last dermatology
review"), an examination heading ("neurological examination") or a differential ("endocrine
disorders"). Only nine are the visit itself -- "presents to the dermatology clinic", "attended the
cardiology clinic", "presents for routine endocrine follow-up" -- and those read as the outreach clinic
a health centre really does host, so they stay. A signature naming the specialty is not evidence either:
it restates the label.

The discrimination is visible in the split. Internal medicine names itself once in a hundred and
fifty-one notes, and neurology names itself in forty-four of forty-six, and most of those are an examination heading
or a follow-up due; one is a label and the other is a sentence about a specialist's review.

What moves is the field, and it moves inside its own cadre's enum, which is how
`let_an_adults_note_be_credited_to_an_adults_clinician` moved three hundred and sixty-nine
paediatric cadres off the adults they were credited with. Every one of these is a doctor, by the
`Dr.` the corpus reserves for one, so each takes `General Practitioner / Family Medicine` -- the
specialty paired with this tier two thousand nine hundred and twenty-five times already.

Nothing else moves. The facility tier stays, so no visit is relocated to a hospital that could run
tests its own record says were unavailable, and the author's name, sex and the note itself are
untouched.

Usage:
    python src/sampling/let_a_health_centre_note_be_credited_to_its_own_cadre.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

AT_A_HEALTH_CENTRE = "Primary Health Centre"
A_DOCTOR_IS_TITLED = "Dr."
A_GENERALIST = "General Practitioner / Family Medicine"
# The specialties a health centre is staffed by, which include the two that are general by
# definition: emergency medicine covers a casualty room and public health medicine a district post.
ALREADY_GENERAL = frozenset({A_GENERALIST, "Family Medicine", "General Clinical Officer",
                             "General/Staff Nurse", "Emergency Medicine",
                             "Public Health Medicine"})
# Paediatrics is not a hospital specialty at this tier. The corpus staffs a health centre with
# ninety-two paediatric clinical officers, and every one of the seventy-one paediatricians writing
# here is seeing a child -- which is what
# `let_an_adults_note_be_credited_to_an_adults_clinician` exists to keep, having moved the
# paediatric cadres off the fifty-three adults they had been credited with and left the children
# theirs.
A_CADRE_A_CHILD_IS_SEEN_BY = frozenset({"Pediatrics"})
# How a note names the specialty its author holds, where it names it at all.
AS_A_NOTE_NAMES_IT: Dict[str, str] = {
    "Internal Medicine": r"internal medicine",
    "Dermatology": r"dermatolog",
    "Pediatrics": r"paediatric|pediatric",
    "Psychiatry": r"psychiatr",
    "Infectious Disease": r"infectious disease",
    "Neurology": r"neurolog",
    "Endocrinology": r"endocrin",
    "Cardiology": r"cardiolog",
    "Nephrology": r"nephrolog|renal clinic",
    "Geriatric Medicine": r"geriatric",
    "Obstetrics & Gynecology": r"obstetric|gynaecolog|gynecolog",
    "ENT Surgery (Otolaryngology)": r"otolaryngolog",
    "Ophthalmology": r"ophthalmolog",
    "Radiology": r"radiolog",
    "Oncology": r"oncolog",
    "General Surgery": r"surgical team",
    "Orthopedic Surgery": r"orthopaed|orthoped",
    "Palliative Medicine": r"palliative",
    "Anesthesiology": r"anaesthe|anesthe",
    "Pathology": r"patholog",
}

# What a note says when the specialty is the visit itself, "presents for routine cardiology follow-up",
# "attended the cardiology clinic". A specialty named as a referral, a future follow-up, a past review,
# an examination heading ("neurological examination") or a differential ("endocrine disorders") is
# said about someone else, and so is the signature, which restates the label rather than checking it.
A_HYPHEN_OR_SPACE = r"[\s\-\u2010\u2011]"
AS_THE_VISIT_OPENS = r"(?:attend(?:s|ed)|presents?|presented|seen)(?: (?:to|for|at|in))?"
AS_THE_VISIT_IS_NAMED = (rf"{A_HYPHEN_OR_SPACE}(?:clinic|follow{A_HYPHEN_OR_SPACE}?up|review|consultation"
                         rf"|visit|appointment)")

NOTES_AT_A_HEALTH_CENTRE = 5470
OF_THOSE_A_DOCTOR_WITH_A_HOSPITAL_SPECIALTY = 564
OF_THOSE_WHOSE_NOTE_NEVER_NAMES_IT = 417
OF_THOSE_WHOSE_NOTE_NAMES_IT = 147
# Read again, a hundred and forty-seven names are mostly a referral, a follow-up due or an earlier review.
OF_THOSE_WHOSE_NOTE_ONLY_MENTIONS_IT = 138
OF_THOSE_WHOSE_NOTE_IS_THE_VISIT_ITSELF = 9
# And seventy-one paediatricians, every one of them seeing a child, which this tier staffs for.
PAEDIATRICIANS_SEEING_A_CHILD = 71
GENERALISTS_THE_TIER_ALREADY_HOLDS = 2925


def the_prose_of(event: Dict[str, Any]) -> str:
    """Everything one visit's note says, lowercased, for reading the specialty out of."""
    body = ((event.get("note") or {}).get("note") or {})
    return " ".join(str(value) for value in body.values() if isinstance(value, str)).lower()


def the_note_is_the_visit_of(specialty: str, prose: str) -> bool:
    """Whether a note's own visit is a clinic of this specialty rather than a mention of one.

    Args:
        specialty: The hospital specialty the author holds.
        prose: The note's text, lowercased.

    Returns:
        `True` where the note says it is attending, presenting to or seeing the patient for that
        specialty's clinic, follow-up or review.
    """
    named = AS_A_NOTE_NAMES_IT.get(specialty)
    if named is None:
        return False
    opening = rf"{AS_THE_VISIT_OPENS}{A_HYPHEN_OR_SPACE}+(?:(?:the|his|her|their|a|an|routine|outpatient|scheduled){A_HYPHEN_OR_SPACE}+)*"
    return bool(re.search(rf"{opening}(?:{named})\w*{AS_THE_VISIT_IS_NAMED}", prose))


def the_specialty_only_labelling_the_note(event: Dict[str, Any]) -> Optional[str]:
    """The hospital specialty a health centre note carries and never mentions.

    Args:
        event: One visit.

    Returns:
        The specialty to move off it, or `None` where the note is not one of these -- because the
        author is not a doctor at a health centre, because the specialty is one the tier is staffed
        by, or because the note is itself a visit to that specialty's clinic.
    """
    author = (event.get("note") or {}).get("author_role") or {}
    if str(author.get("facility_tier") or "") != AT_A_HEALTH_CENTRE:
        return None
    if not str(author.get("name") or "").startswith(A_DOCTOR_IS_TITLED):
        return None
    specialty = str(author.get("specialty") or "")
    if specialty in ALREADY_GENERAL or specialty in A_CADRE_A_CHILD_IS_SEEN_BY:
        return None
    if specialty not in AS_A_NOTE_NAMES_IT:
        return None
    if the_note_is_the_visit_of(specialty, the_prose_of(event)):
        return None
    return specialty


def the_cadre_settled(event: Dict[str, Any]) -> bool:
    """Credit one health centre note to the generalist its tier is staffed by, in place.

    Args:
        event: The visit, corrected in place.

    Returns:
        Whether the specialty was written.
    """
    if the_specialty_only_labelling_the_note(event) is None:
        return False
    ((event.get("note") or {}).get("author_role") or {})["specialty"] = A_GENERALIST
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Credit one cohort's health centre notes to the cadre that staffs them."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    moved: Counter = Counter()
    for events in charts.values():
        for event in events:
            was = the_specialty_only_labelling_the_note(event)
            if was is not None and the_cadre_settled(event):
                moved[was] += 1
    if moved and not dry_run:
        write(path, charts)
    if not moved:
        return {}
    return {"a hospital specialty labelling a health centre note": sum(moved.values()),
            **{f"of those, {name.lower()}": count for name, count in moved.most_common(5)}}


def main() -> None:
    """Let every health centre note name the cadre that wrote it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
