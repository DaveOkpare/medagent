"""
Files every conversation under a category its own condition can honestly be filed under.

A segment carries a clinical category beside its condition -- the body of medicine the
conversation sits in -- and `integrity_rules.acceptable_categories` says which ones a condition
can take: the categories the corpus's own disease catalog lists it under, the one its profile
names, the one its kind implies, and the life-stage categories the patient's age admits. A hundred
and nine segments carry a category none of those allow, and the class divides by which half the
value came from.

Seventeen are the catalog being behind the corpus rather than the data being wrong, and the schema
answers them. An acne management plan for an adult of thirty-four is filed under dermatology, which
is where the corpus files contact dermatitis a hundred and thirteen times, eczema thirty-four and
acne vulgaris five, and where the catalog's only home for it is adolescent health. Eight body-image
and disordered-eating conversations, all with adults between twenty-two and thirty, are filed under
mental and behavioural health, which is the corpus's own majority for that topic and again not the
catalog's adolescent listing. A diphtheria in a man of twenty-six is filed under communicable
disease, as the corpus files mumps thirty-five times and measles twenty-eight, against a catalog
that lists diphtheria only under child health. And an antenatal booking visit is filed under
maternal health, where the corpus files all fourteen of its antenatal topics, against a catalog
listing of preventive care. Four profiles gain a category of their own, and the filings stand.

Ninety-two are the data being wrong rather than the rule, and in ninety of them it is the filing.
Fifty-six are a time-critical emergency filed as the
management of a chronic illness -- a hypertensive emergency, a diabetic ketoacidosis, a stroke, a
status epilepticus, a Guillain-Barre syndrome -- in a conversation looking back at the crisis
admission the chart holds or asking what the illness was. Nineteen are a meningitis the condition's
own name calls non-epidemic, filed under epidemic and outbreak-prone disease, which is the filing
the corpus keeps for the meningitis-belt epidemic it names separately. Fourteen are a vitamin A
deficiency filed under eye health, where the deficiency is a nutritional one and the corpus files
it under nutrition sixty-six times. Two are a sickle-cell disease filed as a communicable one, and
one a hypovolaemic shock filed as a digestive complaint.

Seventy-four of the ninety are faulted by the corpus's own majority as well as by the rule, and the
sixteen that are not are decided by the name beside them: the eight hypertensive emergencies filed
as chronic management are the majority of that name, but the corpus files the twenty-two segments
of 'Hypertensive Crisis (urgency/emergency)' as emergencies; the four diabetic ketoacidoses the
same way against twenty-seven of 'Diabetic Ketoacidosis (DKA)'; three appendicitis and one
hypovolaemic shock take the category their own profile names.

Two of the nineteen meningitis conversations are not a filing fault at all, and refiling them
would have buried the real one. Their briefs quote a visit diagnosed as epidemic meningococcal
meningitis "during the dry-season meningitis epidemic", treated on the WHO epidemic protocol with
a reactive vaccination campaign, and their patients are Chadian -- so the epidemic filing is right
and it was the topic that had been moved, by `let_the_illness_belong_where_the_patient_lives`,
whose list of belt peoples is read against ethnicity and did not hold the Toubou. That pass owns
both halves and now restores them, after which this rule faults neither.

No brief anywhere in the corpus quotes its own category, so a refiling has nothing in prose to
follow -- which is why this pass writes one field and nothing else.

The stored difficulty of a graded session is scored partly on how rare its category is, so
`let_every_graded_session_be_scored_on_todays_corpus` has to run after this.

Usage:
    python src/sampling/let_every_chat_be_filed_under_a_category_its_condition_allows.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.condition_profiles import profile_for
from data.corpus_files import write
from sampling.integrity_rules import acceptable_categories, build_patient_context, segment_scope
from sampling.let_the_schema_grade_every_condition_a_chat_names import the_category_settled

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "session_seeds.json", "emr.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json", "emr_eval.json")}

# What was measured, as the docstring sets it out. A re-run finds nothing.
FILINGS_THE_RULE_FAULTS = 109
FILINGS_THE_SCHEMA_ANSWERED = 17
NAMES_THE_SCHEMA_NOW_FILES_ITSELF = 4
FILINGS_SETTLED = 90
OF_THOSE_AN_EMERGENCY_FILED_AS_CHRONIC_MANAGEMENT = 56
OF_THOSE_A_SPORADIC_MENINGITIS_FILED_AS_AN_EPIDEMIC = 17
OF_THOSE_A_NUTRITIONAL_DEFICIENCY_FILED_AS_EYE_DISEASE = 14
OF_THOSE_A_LIFELONG_ILLNESS_FILED_AS_COMMUNICABLE = 2
OF_THOSE_A_SHOCK_FILED_AS_A_DIGESTIVE_COMPLAINT = 1
# How the corpus itself reads the ninety: its majority filing for the condition either faults the
# same segments, or carries them and is refused by the name beside it.
FILINGS_THE_CORPUS_MAJORITY_ALSO_FAULTS = 74
FILINGS_DECIDED_BY_THE_NAME_BESIDE_THEM = 16
# Refuted rather than repaired: nothing in prose states a category.
BRIEFS_QUOTING_THEIR_OWN_CATEGORY = 0
# Left to the pass that owns both halves, which restores the epidemic it had taken off them.
ILLNESSES_ANOTHER_PASS_RESTORED = 2


def needs_a_filing_its_condition_allows(segment: Dict[str, Any], age_then: float) -> bool:
    """Whether a segment carries a category its own condition cannot be filed under.

    Args:
        segment: The conversation.
        age_then: The patient's age at the conversation, which decides the life-stage filings.

    Returns:
        Whether the house rule faults the filing.
    """
    name = segment["specific_condition_name"]
    allowed = acceptable_categories(name, profile_for(name), age_then)
    return bool(allowed) and segment["category"] not in allowed


def the_record_settled(patient: Dict[str, Any], record: Dict[str, Any],
                       encounters: Any) -> int:
    """File every conversation on one record where its condition belongs, in place.

    Args:
        patient: The patient the conversations belong to.
        record: Their conversations, corrected in place.
        encounters: Their visits, read for the age each conversation happened at.

    Returns:
        How many filings moved.
    """
    context = build_patient_context(patient, encounters or [])
    moved = 0
    for session in record.get("sessions") or []:
        scope = segment_scope(context, session)
        for segment in session.get("segments") or []:
            if needs_a_filing_its_condition_allows(segment, scope.age_then):
                moved += the_category_settled(segment, scope.age_then)
    return moved


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """File one cohort's conversations under the categories their conditions allow."""
    patients_file, seed_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    encounters = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    moved = sum(the_record_settled(patient, seeds.get(patient["mrn_no"]) or {},
                                   encounters.get(patient["mrn_no"]))
                for patient in patients)
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return {"conversations filed under a category their condition allows": moved}


def main() -> None:
    """Let every conversation be filed under a category its condition allows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
